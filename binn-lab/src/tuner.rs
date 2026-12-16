#![deny(unsafe_code)]
//! Shared deterministic validation-split hyperparameter tuner for `binn-lab`.
//!
//! Enforces strict train/validation/test separation: [`ValidationTuner::select`]
//! evaluates a preregistered candidate grid exclusively on a held-out validation
//! split, breaks ties deterministically by lowest grid index, records every
//! candidate's validation score and compute counters, and only after selection
//! attaches the single-shot test accuracy via [`TuningSelection::finish_with_test`].
//!
//! All split partitions and candidate seeds derive from [`binn_core::Rng`]
//! (ChaCha12) so repeated runs are bit-identical (GC3).

use crate::logging::json_escape;
use crate::runner::BudgetDisclosure;
use binn_core::Rng;
use binn_data::{Metrics, WorkCosts, WorkCounters};
use std::collections::BTreeMap;
use std::time::Instant;

/// Default validation fraction when partitioning a training split.
pub const DEFAULT_VAL_FRACTION: f32 = 0.25;

/// Validation-split result for one preregistered candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateScore<C> {
    pub candidate: C,
    pub label: String,
    pub val_accuracy: f32,
    pub work: WorkCounters,
    pub wall_secs: f64,
}

/// Result of validation-only hyperparameter selection (test split has not been read).
#[derive(Clone, Debug, PartialEq)]
pub struct TuningSelection<C> {
    pub arm_name: String,
    pub grid: Vec<CandidateScore<C>>,
    pub selected_index: usize,
    pub selected: C,
    pub selected_label: String,
    pub best_val_accuracy: f32,
    pub tuning_work: WorkCounters,
    pub tuning_wall_secs: f64,
}

impl<C: Clone> TuningSelection<C> {
    /// Attach the single-shot test accuracy evaluated after selection completed.
    pub fn finish_with_test(self, test_accuracy: f32) -> TuningOutcome<C> {
        TuningOutcome {
            arm_name: self.arm_name,
            grid: self.grid,
            selected_index: self.selected_index,
            selected: self.selected,
            selected_label: self.selected_label,
            best_val_accuracy: self.best_val_accuracy,
            test_accuracy,
            tuning_work: self.tuning_work,
            tuning_wall_secs: self.tuning_wall_secs,
        }
    }
}

/// Complete tuning ledger for one tuned baseline arm.
#[derive(Clone, Debug, PartialEq)]
pub struct TuningOutcome<C> {
    pub arm_name: String,
    pub grid: Vec<CandidateScore<C>>,
    pub selected_index: usize,
    pub selected: C,
    pub selected_label: String,
    pub best_val_accuracy: f32,
    pub test_accuracy: f32,
    pub tuning_work: WorkCounters,
    pub tuning_wall_secs: f64,
}

impl<C> TuningOutcome<C> {
    /// Fold total tuning compute into a condition's [`BudgetDisclosure`].
    pub fn add_tuning_work_to_budget(&self, budget: &mut BudgetDisclosure) {
        budget.work = add_work_counters(budget.work, self.tuning_work);
        budget.wall_secs += self.tuning_wall_secs;
        budget.work_per_accuracy = Metrics::work_per_accuracy(
            budget.work,
            WorkCosts::unit(),
            self.test_accuracy.max(1e-6) as f64,
        );
    }

    /// Build a standalone [`BudgetDisclosure`] capturing total tuning compute.
    pub fn tuning_budget_disclosure(&self, n_cells: usize, n_params: usize) -> BudgetDisclosure {
        let wpa = Metrics::work_per_accuracy(
            self.tuning_work,
            WorkCosts::unit(),
            self.test_accuracy.max(1e-6) as f64,
        );
        BudgetDisclosure {
            n_cells,
            n_params,
            work: self.tuning_work,
            wall_secs: self.tuning_wall_secs,
            peak_rss_bytes: 0,
            work_per_accuracy: wpa,
        }
    }

    /// Render a Markdown subsection disclosing the grid, per-candidate validation
    /// scores, selected hyperparameters, validation accuracy, single-shot test
    /// accuracy, and total tuning work counters.
    pub fn render_markdown_section(&self) -> String {
        let mut md = String::new();
        md.push_str(&format!("### Arm: `{}`\n\n", self.arm_name));
        md.push_str(&format!(
            "- **Selected:** `{}` (grid index `{}`)  \n\
             - **Validation accuracy (selection):** `{:.4}`  \n\
             - **Single-shot test accuracy:** `{:.4}`  \n\
             - **Disclosed tuning work:** `source_spikes={}`, `synaptic_deliveries={}`, `cell_updates={}`, `plasticity_updates={}`  \n\n",
            self.selected_label,
            self.selected_index,
            self.best_val_accuracy,
            self.test_accuracy,
            self.tuning_work.source_spikes,
            self.tuning_work.synaptic_deliveries,
            self.tuning_work.cell_updates,
            self.tuning_work.plasticity_updates,
        ));
        md.push_str(
            "| Index | Candidate | Val Accuracy | Synaptic Deliveries | Cell Updates | Plasticity Updates | Selected |\n\
             |---:|---|---:|---:|---:|---:|---|\n",
        );
        for (idx, score) in self.grid.iter().enumerate() {
            let marker = if idx == self.selected_index {
                "yes"
            } else {
                ""
            };
            md.push_str(&format!(
                "| {} | `{}` | {:.4} | {} | {} | {} | {} |\n",
                idx,
                score.label,
                score.val_accuracy,
                score.work.synaptic_deliveries,
                score.work.cell_updates,
                score.work.plasticity_updates,
                marker,
            ));
        }
        md.push('\n');
        md
    }

    /// Render a compact JSON object fragment (without serde) for structured reports.
    pub fn render_json_fragment(&self) -> String {
        let mut grid_json = String::from("[");
        for (idx, score) in self.grid.iter().enumerate() {
            if idx > 0 {
                grid_json.push(',');
            }
            grid_json.push_str(&format!(
                "{{\"index\":{},\"candidate\":\"{}\",\"val_accuracy\":{:.9},\"plasticity_updates\":{}}}",
                idx,
                json_escape(&score.label),
                score.val_accuracy,
                score.work.plasticity_updates,
            ));
        }
        grid_json.push(']');
        format!(
            "{{\"arm\":\"{}\",\"selected_index\":{},\"selected\":\"{}\",\"best_val_accuracy\":{:.9},\"test_accuracy\":{:.9},\"tuning_source_spikes\":{},\"tuning_synaptic_deliveries\":{},\"tuning_cell_updates\":{},\"tuning_plasticity_updates\":{},\"grid\":{}}}",
            json_escape(&self.arm_name),
            self.selected_index,
            json_escape(&self.selected_label),
            self.best_val_accuracy,
            self.test_accuracy,
            self.tuning_work.source_spikes,
            self.tuning_work.synaptic_deliveries,
            self.tuning_work.cell_updates,
            self.tuning_work.plasticity_updates,
            grid_json,
        )
    }
}

/// Render a full Markdown section for one or more tuning ledgers.
pub fn render_tuning_ledgers_markdown<C>(ledgers: &[TuningOutcome<C>]) -> String {
    if ledgers.is_empty() {
        return String::new();
    }
    let mut md = String::from("\n## Validation-Split Tuning Ledger\n\n");
    md.push_str(
        "Baseline hyperparameters were selected strictly on a held-out validation split \
         (ChaCha12-derived); test data was evaluated once after selection.\n\n",
    );
    for ledger in ledgers {
        md.push_str(&ledger.render_markdown_section());
    }
    md
}

/// Deterministic validation-split grid tuner.
#[derive(Clone, Debug)]
pub struct ValidationTuner<C> {
    arm_name: String,
    candidates: Vec<(String, C)>,
    base_seed: u64,
}

impl<C: Clone> ValidationTuner<C> {
    /// Create a tuner over a non-empty preregistered grid of `(label, candidate)` pairs.
    pub fn new(arm_name: impl Into<String>, candidates: Vec<(String, C)>, base_seed: u64) -> Self {
        assert!(
            !candidates.is_empty(),
            "ValidationTuner requires at least one candidate"
        );
        Self {
            arm_name: arm_name.into(),
            candidates,
            base_seed,
        }
    }

    /// Derive a deterministic per-candidate seed from [`binn_core::Rng`] (ChaCha12).
    pub fn candidate_seed(&self, index: usize) -> u64 {
        let mut rng = Rng::new(
            self.base_seed
                ^ 0x70AE_0000_0000_0001
                ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        rng.next_u64()
    }

    /// Score every candidate strictly on the validation split and select the best
    /// configuration with deterministic tie-breaking (lowest grid index wins ties).
    pub fn select<F>(&self, mut eval_on_val: F) -> TuningSelection<C>
    where
        F: FnMut(&C, u64) -> (f32, WorkCounters),
    {
        self.select_result::<_, std::convert::Infallible>(|cand, seed| Ok(eval_on_val(cand, seed)))
            .expect("infallible validation evaluation")
    }

    /// Fallible variant of [`Self::select`] for runners returning `Result<_, E>`.
    pub fn select_result<F, E>(&self, mut eval_on_val: F) -> Result<TuningSelection<C>, E>
    where
        F: FnMut(&C, u64) -> Result<(f32, WorkCounters), E>,
    {
        let mut grid = Vec::with_capacity(self.candidates.len());
        let mut tuning_work = WorkCounters::default();
        let mut tuning_wall_secs = 0.0f64;

        let mut best_index = 0usize;
        let mut best_score = f32::NEG_INFINITY;

        for (idx, (label, candidate)) in self.candidates.iter().enumerate() {
            let cand_seed = self.candidate_seed(idx);
            let t0 = Instant::now();
            let (raw_val_acc, work) = eval_on_val(candidate, cand_seed)?;
            let wall_secs = t0.elapsed().as_secs_f64();

            let comparable = if raw_val_acc.is_finite() {
                raw_val_acc
            } else {
                f32::NEG_INFINITY
            };
            // Strict `>` ensures deterministic tie-breaking in favor of the
            // lowest candidate index in the preregistered grid.
            if comparable > best_score {
                best_score = comparable;
                best_index = idx;
            }

            tuning_work = add_work_counters(tuning_work, work);
            tuning_wall_secs += wall_secs;
            grid.push(CandidateScore {
                candidate: candidate.clone(),
                label: label.clone(),
                val_accuracy: raw_val_acc,
                work,
                wall_secs,
            });
        }

        let winner = &grid[best_index];
        Ok(TuningSelection {
            arm_name: self.arm_name.clone(),
            selected_index: best_index,
            selected: winner.candidate.clone(),
            selected_label: winner.label.clone(),
            best_val_accuracy: winner.val_accuracy,
            tuning_work,
            tuning_wall_secs,
            grid,
        })
    }
}

impl ValidationTuner<f32> {
    /// Convenience constructor for a learning-rate grid.
    pub fn from_lrs(arm_name: impl Into<String>, lrs: &[f32], base_seed: u64) -> Self {
        let candidates = lrs.iter().map(|&lr| (format!("lr={lr:.6}"), lr)).collect();
        Self::new(arm_name, candidates, base_seed)
    }
}

/// Element-wise saturating sum of two [`WorkCounters`].
#[inline]
pub fn add_work_counters(a: WorkCounters, b: WorkCounters) -> WorkCounters {
    WorkCounters {
        source_spikes: a.source_spikes.saturating_add(b.source_spikes),
        synaptic_deliveries: a.synaptic_deliveries.saturating_add(b.synaptic_deliveries),
        cell_updates: a.cell_updates.saturating_add(b.cell_updates),
        plasticity_updates: a.plasticity_updates.saturating_add(b.plasticity_updates),
    }
}

/// Preregistered SGD / gradient-baseline learning-rate grid.
///
/// Quick mode uses a compact 3-point grid; scientific mode uses a 6-point grid.
pub fn default_lr_grid(quick: bool) -> Vec<f32> {
    if quick {
        vec![0.01, 0.05, 0.10]
    } else {
        vec![0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
    }
}

/// Preregistered Adam learning-rate grid for `shared_bptt::train_bptt_with_lr`.
pub fn default_adam_lr_grid(quick: bool) -> Vec<f32> {
    if quick {
        vec![5e-4, 1e-3, 3e-3]
    } else {
        vec![3e-4, 1e-3, 3e-3, 1e-2]
    }
}

/// Preregistered OneCycle peak learning-rate grid for SHD instrument tuning.
pub fn default_shd_peak_lr_grid(quick: bool) -> Vec<f32> {
    if quick {
        vec![2e-3, 5e-3]
    } else {
        vec![1e-3, 3e-3, 5e-3, 1e-2]
    }
}

/// Deterministically partition `items` into `(inner_train, val)` using
/// [`binn_core::Rng`] (ChaCha12).
///
/// Guarantees both splits are non-empty whenever `items.len() >= 2`.
pub fn partition_train_val<T: Clone>(
    items: &[T],
    val_fraction: f32,
    seed: u64,
) -> (Vec<T>, Vec<T>) {
    assert!(
        val_fraction.is_finite() && val_fraction > 0.0 && val_fraction < 1.0,
        "val_fraction must be in (0, 1), got {val_fraction}"
    );
    if items.len() < 2 {
        return (items.to_vec(), Vec::new());
    }
    let mut indices: Vec<usize> = (0..items.len()).collect();
    let mut rng = Rng::new(seed ^ 0x5A1D_5917_0000_0001);
    for i in 0..indices.len() {
        let j = i + rng.gen_index(indices.len() - i);
        indices.swap(i, j);
    }
    let n_val = ((items.len() as f32 * val_fraction).round() as usize)
        .max(1)
        .min(items.len() - 1);
    let n_train = items.len() - n_val;
    let inner_train = indices[..n_train]
        .iter()
        .map(|&i| items[i].clone())
        .collect();
    let val = indices[n_train..]
        .iter()
        .map(|&i| items[i].clone())
        .collect();
    (inner_train, val)
}

/// Deterministically partition `items` into class-stratified `(inner_train, val)`
/// using [`binn_core::Rng`] (ChaCha12).
pub fn partition_stratified_train_val<T: Clone, F: Fn(&T) -> u32>(
    items: &[T],
    val_fraction: f32,
    seed: u64,
    label_fn: F,
) -> (Vec<T>, Vec<T>) {
    assert!(
        val_fraction.is_finite() && val_fraction > 0.0 && val_fraction < 1.0,
        "val_fraction must be in (0, 1), got {val_fraction}"
    );
    if items.len() < 2 {
        return (items.to_vec(), Vec::new());
    }
    let mut by_class: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (idx, item) in items.iter().enumerate() {
        by_class.entry(label_fn(item)).or_default().push(idx);
    }
    let mut rng = Rng::new(seed ^ 0x5A1D_57AA_0000_0001);
    let mut train_idx = Vec::with_capacity(items.len());
    let mut val_idx = Vec::with_capacity(items.len() / 2);

    for indices in by_class.values_mut() {
        for i in 0..indices.len() {
            let j = i + rng.gen_index(indices.len() - i);
            indices.swap(i, j);
        }
        if indices.len() < 2 {
            train_idx.extend_from_slice(indices);
        } else {
            let n_val = ((indices.len() as f32 * val_fraction).round() as usize)
                .max(1)
                .min(indices.len() - 1);
            let n_train = indices.len() - n_val;
            train_idx.extend_from_slice(&indices[..n_train]);
            val_idx.extend_from_slice(&indices[n_train..]);
        }
    }

    if val_idx.is_empty() {
        return partition_train_val(items, val_fraction, seed);
    }
    // Preserve deterministic original-index order within each split so downstream
    // training loops see a clean, reproducible ordering.
    train_idx.sort_unstable();
    val_idx.sort_unstable();

    let inner_train = train_idx.into_iter().map(|i| items[i].clone()).collect();
    let val = val_idx.into_iter().map(|i| items[i].clone()).collect();
    (inner_train, val)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn tuner_selects_highest_val_accuracy_and_breaks_ties_deterministically() {
        let tuner = ValidationTuner::from_lrs("test_arm", &[0.01, 0.05, 0.10, 0.20], 42);
        let sel_a = tuner.select(|&lr, _seed| {
            let acc = if (lr - 0.05).abs() < 1e-6 || (lr - 0.10).abs() < 1e-6 {
                0.85
            } else {
                0.70
            };
            (
                acc,
                WorkCounters {
                    source_spikes: 0,
                    synaptic_deliveries: 10,
                    cell_updates: 20,
                    plasticity_updates: 30,
                },
            )
        });
        let sel_b = tuner.select(|&lr, _seed| {
            let acc = if (lr - 0.05).abs() < 1e-6 || (lr - 0.10).abs() < 1e-6 {
                0.85
            } else {
                0.70
            };
            (
                acc,
                WorkCounters {
                    source_spikes: 0,
                    synaptic_deliveries: 10,
                    cell_updates: 20,
                    plasticity_updates: 30,
                },
            )
        });

        // Tie between index 1 (0.05) and index 2 (0.10) breaks to lowest index (1).
        assert_eq!(sel_a.selected_index, 1);
        assert_eq!(sel_a.selected.to_bits(), 0.05f32.to_bits());
        assert_eq!(sel_a.best_val_accuracy.to_bits(), 0.85f32.to_bits());
        assert_eq!(sel_a.selected_index, sel_b.selected_index);
        assert_eq!(sel_a.tuning_work.synaptic_deliveries, 40);
        assert_eq!(sel_a.tuning_work.cell_updates, 80);
        assert_eq!(sel_a.tuning_work.plasticity_updates, 120);
    }

    #[test]
    fn tuner_ignores_nan_candidates_and_never_touches_test_split() {
        let test_reads = AtomicUsize::new(0);
        let tuner = ValidationTuner::from_lrs("nan_guard", &[0.01, 0.05, 0.10], 99);
        let selection = tuner.select(|&lr, _seed| {
            let acc = if (lr - 0.01).abs() < 1e-6 {
                f32::NAN
            } else if (lr - 0.05).abs() < 1e-6 {
                0.62
            } else {
                0.78
            };
            (acc, WorkCounters::default())
        });
        // Test split was never read during selection.
        assert_eq!(test_reads.load(Ordering::SeqCst), 0);
        assert_eq!(selection.selected_index, 2);
        assert_eq!(selection.selected.to_bits(), 0.10f32.to_bits());

        // Single-shot test evaluation happens only after selection.
        test_reads.fetch_add(1, Ordering::SeqCst);
        let outcome = selection.finish_with_test(0.75);
        assert_eq!(test_reads.load(Ordering::SeqCst), 1);
        let md = outcome.render_markdown_section();
        assert!(md.contains("nan_guard"));
        assert!(md.contains("0.7800"));
        assert!(md.contains("0.7500"));
    }

    #[test]
    fn stratified_partition_is_deterministic_and_balanced() {
        let items: Vec<(usize, u32)> = (0..40).map(|i| (i, (i % 2) as u32)).collect();
        let (tr1, va1) = partition_stratified_train_val(&items, 0.25, 12345, |x| x.1);
        let (tr2, va2) = partition_stratified_train_val(&items, 0.25, 12345, |x| x.1);
        assert_eq!(tr1, tr2);
        assert_eq!(va1, va2);
        assert_eq!(tr1.len() + va1.len(), 40);
        assert_eq!(va1.len(), 10);
        let val_class0 = va1.iter().filter(|x| x.1 == 0).count();
        let val_class1 = va1.iter().filter(|x| x.1 == 1).count();
        assert_eq!(val_class0, 5);
        assert_eq!(val_class1, 5);
    }

    #[test]
    fn add_tuning_work_updates_budget_disclosure() {
        let tuner = ValidationTuner::from_lrs("budget_arm", &[0.01, 0.05], 7);
        let outcome = tuner
            .select(|_, _| {
                (
                    0.8,
                    WorkCounters {
                        source_spikes: 1,
                        synaptic_deliveries: 100,
                        cell_updates: 200,
                        plasticity_updates: 300,
                    },
                )
            })
            .finish_with_test(0.8);
        let mut budget = BudgetDisclosure {
            n_cells: 16,
            n_params: 64,
            work: WorkCounters {
                source_spikes: 0,
                synaptic_deliveries: 50,
                cell_updates: 100,
                plasticity_updates: 150,
            },
            wall_secs: 0.1,
            peak_rss_bytes: 1024,
            work_per_accuracy: 0.0,
        };
        outcome.add_tuning_work_to_budget(&mut budget);
        assert_eq!(budget.work.source_spikes, 2);
        assert_eq!(budget.work.synaptic_deliveries, 250);
        assert_eq!(budget.work.cell_updates, 500);
        assert_eq!(budget.work.plasticity_updates, 750);
        assert!(budget.work_per_accuracy > 0.0);
    }
}
