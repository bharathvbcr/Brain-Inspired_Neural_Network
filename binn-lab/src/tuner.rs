//! Work-budgeted successive halving tuner for BINN benchmarks.
//!
//! Provides a single deterministic multi-fidelity hyperparameter tuning engine
//! capped by [`WorkCounters`] so local and gradient/backprop arms share an
//! equalized cumulative modeled work ceiling across every BINN suite.
//!
//! Modeled work from [`Metrics::total_work`] is an auditable software operation
//! proxy and is **never** hardware energy; every ledger accompanies modeled
//! work with measured wall-clock time and peak RSS.

use std::collections::BTreeMap;
use std::time::Instant;

use binn_core::Rng;
use binn_data::{Metrics, WorkCosts, WorkCounters};

use crate::guards::{CeilingHealth, ReadoutAudit, StimulusProbe};
use crate::runner::{mean_var, std_error};

/// Saturating sum of two disjoint [`WorkCounters`].
#[inline]
pub fn add_work_counters(a: WorkCounters, b: WorkCounters) -> WorkCounters {
    WorkCounters {
        source_spikes: a.source_spikes.saturating_add(b.source_spikes),
        synaptic_deliveries: a.synaptic_deliveries.saturating_add(b.synaptic_deliveries),
        cell_updates: a.cell_updates.saturating_add(b.cell_updates),
        plasticity_updates: a.plasticity_updates.saturating_add(b.plasticity_updates),
    }
}

/// Best-effort peak resident set size in bytes (0 if unavailable).
pub fn measure_peak_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    let kb: u64 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                    return kb.saturating_mul(1024);
                }
            }
        }
        0
    }
    #[cfg(target_os = "macos")]
    {
        use std::process::Command;
        let pid = std::process::id().to_string();
        if let Ok(out) = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output() {
            if let Ok(s) = String::from_utf8(out.stdout) {
                let kb: u64 = s.trim().parse().unwrap_or(0);
                return kb.saturating_mul(1024);
            }
        }
        0
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

/// Disjoint modeled [`WorkCounters`] for one dense-LIF matched-architecture run.
///
/// Accounts for forward routing, dense synaptic deliveries (including recurrent
/// matrix when `recurrent` is true), cell state updates across all timesteps,
/// and weight/plasticity updates (BPTT backward unroll costs extra per-timestep
/// adjoint deliveries and cell updates relative to online local updates).
pub fn matched_arch_work_counters(
    n_examples: usize,
    epochs: usize,
    hidden: usize,
    timesteps: usize,
    recurrent: bool,
    is_bptt: bool,
) -> WorkCounters {
    let steps = (n_examples as u64).saturating_mul(epochs as u64);
    let h = hidden as u64;
    let t = timesteps as u64;
    let n_in = 2u64;
    let rec_syn = if recurrent { h.saturating_mul(h) } else { 0 };
    let fwd_deliveries_per_step = t.saturating_mul(h.saturating_mul(n_in).saturating_add(rec_syn));
    let fwd_cell_updates_per_step = t.saturating_mul(h);
    let source_spikes = steps.saturating_mul(t.saturating_mul(n_in.saturating_add(h)));
    let plasticity_per_step = h
        .saturating_mul(n_in)
        .saturating_add(rec_syn)
        .saturating_add(h);
    if is_bptt {
        // Forward pass + backward adjoint pass through time.
        WorkCounters {
            source_spikes,
            synaptic_deliveries: steps.saturating_mul(fwd_deliveries_per_step.saturating_mul(2)),
            cell_updates: steps.saturating_mul(fwd_cell_updates_per_step.saturating_mul(2)),
            plasticity_updates: steps.saturating_mul(plasticity_per_step.saturating_mul(2)),
        }
    } else {
        // Forward pass + single online eligibility/three-factor update.
        WorkCounters {
            source_spikes,
            synaptic_deliveries: steps.saturating_mul(fwd_deliveries_per_step),
            cell_updates: steps.saturating_mul(fwd_cell_updates_per_step),
            plasticity_updates: steps.saturating_mul(plasticity_per_step),
        }
    }
}

/// Disjoint modeled [`WorkCounters`] for inference-only evaluation on matched dense-LIF.
pub fn matched_arch_inference_work(
    n_examples: usize,
    hidden: usize,
    timesteps: usize,
    recurrent: bool,
) -> WorkCounters {
    let steps = n_examples as u64;
    let h = hidden as u64;
    let t = timesteps as u64;
    let n_in = 2u64;
    let rec_syn = if recurrent { h.saturating_mul(h) } else { 0 };
    WorkCounters {
        source_spikes: steps.saturating_mul(t.saturating_mul(n_in.saturating_add(h))),
        synaptic_deliveries: steps
            .saturating_mul(t.saturating_mul(h.saturating_mul(n_in).saturating_add(rec_syn))),
        cell_updates: steps.saturating_mul(t.saturating_mul(h)),
        plasticity_updates: 0,
    }
}

/// Disjoint modeled [`WorkCounters`] for [`binn_learn::SharedTemporalNet`] training.
pub fn shared_temporal_work_counters(
    n_examples: usize,
    epochs: usize,
    n_in: usize,
    hidden: usize,
    n_classes: usize,
    timesteps: usize,
    is_bptt: bool,
) -> WorkCounters {
    let steps = (n_examples as u64).saturating_mul(epochs as u64);
    let h = hidden as u64;
    let t = timesteps as u64;
    let inp = n_in as u64;
    let out = n_classes as u64;
    let syn_in = h.saturating_mul(inp);
    let syn_out = h.saturating_mul(out);
    let fwd_deliveries = t.saturating_mul(syn_in).saturating_add(syn_out);
    let fwd_cells = t.saturating_mul(h).saturating_add(out);
    let source_spikes = steps.saturating_mul(t.saturating_mul(inp.saturating_add(h)));
    let plasticity = syn_in.saturating_add(syn_out);
    if is_bptt {
        WorkCounters {
            source_spikes,
            synaptic_deliveries: steps.saturating_mul(fwd_deliveries.saturating_mul(2)),
            cell_updates: steps.saturating_mul(fwd_cells.saturating_mul(2)),
            plasticity_updates: steps.saturating_mul(plasticity.saturating_mul(2)),
        }
    } else {
        WorkCounters {
            source_spikes,
            synaptic_deliveries: steps.saturating_mul(fwd_deliveries),
            cell_updates: steps.saturating_mul(fwd_cells),
            plasticity_updates: steps.saturating_mul(plasticity),
        }
    }
}

/// Build a binary [`ReadoutAudit`] with a [`StimulusProbe`] populated from per-sample state vectors.
pub fn audit_from_rates(preds: &[bool], truths: &[bool], states: &[Vec<f32>]) -> ReadoutAudit {
    let mut probe = StimulusProbe::new();
    for state in states {
        probe.observe_f32(state);
    }
    ReadoutAudit::new(preds, truths, Some(&probe))
}

/// Nested train/validation/test split that isolates the held-out test split
/// from every tuning rung (zero test-set leakage).
#[derive(Clone, Debug)]
pub struct NestedSplit<T> {
    pub inner_train: Vec<T>,
    pub val: Vec<T>,
    pub full_train: Vec<T>,
    pub test: Vec<T>,
}

impl<T: Clone> NestedSplit<T> {
    /// Deterministically partition `train_pool` into `(inner_train, val)` while
    /// preserving `test` completely untouched for single final evaluation.
    pub fn from_train_test(train_pool: &[T], test: &[T], val_fraction: f32, seed: u64) -> Self {
        assert!(
            train_pool.len() >= 2,
            "nested split requires at least 2 training examples"
        );
        assert!(
            !test.is_empty(),
            "nested split requires a non-empty held-out test set"
        );
        assert!(
            val_fraction.is_finite() && val_fraction > 0.0 && val_fraction <= 0.5,
            "val_fraction must be in (0.0, 0.5], got {val_fraction}"
        );

        let n = train_pool.len();
        let n_val = ((n as f32 * val_fraction).round() as usize).clamp(1, n - 1);
        let mut indices: Vec<usize> = (0..n).collect();
        let mut rng = Rng::new(seed ^ 0x5E57_5B17_0000_0001);
        for i in (1..n).rev() {
            let j = rng.gen_index(i + 1);
            indices.swap(i, j);
        }

        let mut val_idx: Vec<usize> = indices[..n_val].to_vec();
        let mut train_idx: Vec<usize> = indices[n_val..].to_vec();
        // Restore deterministic relative ordering within each partition.
        val_idx.sort_unstable();
        train_idx.sort_unstable();

        let inner_train = train_idx
            .into_iter()
            .map(|i| train_pool[i].clone())
            .collect();
        let val = val_idx.into_iter().map(|i| train_pool[i].clone()).collect();

        Self {
            inner_train,
            val,
            full_train: train_pool.to_vec(),
            test: test.to_vec(),
        }
    }
}

/// Preregistered successive-halving schedule capped by cumulative [`WorkCounters`].
#[derive(Clone, Debug, PartialEq)]
pub struct HalvingSchedule {
    /// Per-rung training budgets (e.g. epochs or online passes), non-decreasing.
    pub rungs: Vec<usize>,
    /// Minimum initial rung budget required before the first halving cut
    /// (guards against premature elimination of slow-starting rules).
    pub min_initial_rung_budget: usize,
    /// Reduction factor per rung (`>= 2`); each rung promotes `ceil(n / factor).max(1)`.
    pub halving_factor: usize,
    /// Strict cumulative modeled work cap across all tuning rungs for one arm.
    pub work_budget_cap: f64,
    /// Cost weights applied to [`WorkCounters`] via [`Metrics::total_work`].
    pub work_costs: WorkCosts,
    /// Fraction of training pool held out for validation during tuning.
    pub val_fraction: f32,
    /// Preregistered relative tolerance for cumulative work parity across arms.
    pub work_parity_tolerance: f64,
}

impl HalvingSchedule {
    /// Validate schedule invariants before tuning begins.
    pub fn validate(&self) {
        assert!(!self.rungs.is_empty(), "halving schedule needs >= 1 rung");
        assert!(
            self.min_initial_rung_budget >= 1,
            "min_initial_rung_budget must be >= 1"
        );
        assert!(
            self.rungs[0] >= self.min_initial_rung_budget,
            "initial rung budget {} is below preregistered min_initial_rung_budget {}",
            self.rungs[0],
            self.min_initial_rung_budget
        );
        for w in self.rungs.windows(2) {
            assert!(
                w[1] >= w[0],
                "halving rung budgets must be non-decreasing: {} > {}",
                w[0],
                w[1]
            );
        }
        assert!(
            self.halving_factor >= 2,
            "halving_factor must be >= 2, got {}",
            self.halving_factor
        );
        assert!(
            self.work_budget_cap.is_finite() && self.work_budget_cap > 0.0,
            "work_budget_cap must be finite and positive"
        );
        assert!(
            self.val_fraction.is_finite() && self.val_fraction > 0.0 && self.val_fraction <= 0.5,
            "val_fraction must be in (0.0, 0.5]"
        );
        assert!(
            self.work_parity_tolerance.is_finite() && self.work_parity_tolerance >= 0.0,
            "work_parity_tolerance must be finite and non-negative"
        );
    }
}

/// Output of evaluating one candidate configuration on `(inner_train, val)` at a rung.
#[derive(Clone, Debug)]
pub struct CandidateEval {
    pub val_accuracy: f32,
    pub work: WorkCounters,
    pub activity_sparsity: f32,
}

/// Output of evaluating the winning configuration once on the held-out `test` split.
#[derive(Clone, Debug)]
pub struct TestEval {
    pub test_accuracy: f32,
    pub work: WorkCounters,
    pub activity_sparsity: f32,
    pub readout_audit: ReadoutAudit,
}

/// Ledger entry for one candidate evaluated at one rung.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateRungRecord {
    pub config_index: usize,
    pub config_label: String,
    pub val_accuracy: f32,
    pub work: WorkCounters,
    pub modeled_work: f64,
    pub cumulative_modeled_work: f64,
    pub wall_secs: f64,
    pub peak_rss_bytes: u64,
    pub activity_sparsity: f32,
    pub promoted: bool,
}

/// Ledger entry for one successive-halving rung.
#[derive(Clone, Debug, PartialEq)]
pub struct RungRecord {
    pub rung_index: usize,
    pub rung_budget: usize,
    pub candidates: Vec<CandidateRungRecord>,
    pub promoted_indices: Vec<usize>,
    pub stopped_by_work_cap: bool,
}

/// Complete per-seed tuning + held-out test ledger for a single arm.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmTuningLedger {
    pub arm_name: String,
    pub seed: u64,
    pub work_budget_cap: f64,
    pub rungs: Vec<RungRecord>,
    pub winner_index: usize,
    pub winner_label: String,
    pub winner_budget: usize,
    pub tuning_work: WorkCounters,
    pub tuning_modeled_work: f64,
    pub test_work: WorkCounters,
    pub test_modeled_work: f64,
    pub total_work: WorkCounters,
    pub total_modeled_work: f64,
    pub total_wall_secs: f64,
    pub peak_rss_bytes: u64,
    pub test_accuracy: f32,
    pub activity_sparsity: f32,
    pub readout_audit: ReadoutAudit,
}

/// Multi-seed accuracy and work summary for one arm in a [`SuiteTuningLedger`].
#[derive(Clone, Debug, PartialEq)]
pub struct ArmSpread {
    pub arm_name: String,
    pub n_seeds: usize,
    pub mean_test_accuracy: f32,
    pub variance_test_accuracy: f32,
    pub std_error_test_accuracy: f32,
    pub min_test_accuracy: f32,
    pub max_test_accuracy: f32,
    pub mean_activity_sparsity: f32,
    pub total_tuning_work: WorkCounters,
    pub total_tuning_modeled_work: f64,
    pub total_test_work: WorkCounters,
    pub total_test_modeled_work: f64,
    pub total_combined_work: WorkCounters,
    pub total_combined_modeled_work: f64,
    pub total_wall_secs: f64,
    pub peak_rss_bytes: u64,
    pub any_degenerate_readout: bool,
}

/// Cumulative modeled work parity audit between a treatment (local) arm and a reference arm.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkParityReport {
    pub local_arm: String,
    pub reference_arm: String,
    pub local_tuning_work: f64,
    pub reference_tuning_work: f64,
    pub local_total_work: f64,
    pub reference_total_work: f64,
    pub relative_diff: f64,
    pub tolerance: f64,
    pub parity_ok: bool,
}

/// Full multi-seed, multi-arm structured tuning ledger for a benchmark suite.
#[derive(Clone, Debug, PartialEq)]
pub struct SuiteTuningLedger {
    pub suite_name: String,
    pub config_hash: String,
    pub protocol_version: u64,
    pub schedule: HalvingSchedule,
    pub arm_ledgers: Vec<ArmTuningLedger>,
    pub arm_spreads: Vec<ArmSpread>,
    pub ceiling_health: Option<CeilingHealth>,
    pub work_parity: Option<WorkParityReport>,
}

impl SuiteTuningLedger {
    /// Assemble a [`SuiteTuningLedger`] from per-seed arm ledgers.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        suite_name: impl Into<String>,
        config_hash: impl Into<String>,
        protocol_version: u64,
        schedule: HalvingSchedule,
        arm_ledgers: Vec<ArmTuningLedger>,
        local_arm_name: Option<&str>,
        reference_arm_name: Option<&str>,
        chance: f32,
    ) -> Self {
        let mut by_arm: BTreeMap<String, Vec<&ArmTuningLedger>> = BTreeMap::new();
        for ledger in &arm_ledgers {
            by_arm
                .entry(ledger.arm_name.clone())
                .or_default()
                .push(ledger);
        }

        let mut arm_spreads = Vec::with_capacity(by_arm.len());
        for (arm_name, entries) in &by_arm {
            let accs: Vec<f32> = entries.iter().map(|e| e.test_accuracy).collect();
            let (mean_acc, var_acc) = mean_var(&accs);
            let se_acc = std_error(&accs);
            let min_acc = accs.iter().copied().fold(f32::INFINITY, f32::min);
            let max_acc = accs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mean_sparsity = entries.iter().map(|e| e.activity_sparsity).sum::<f32>()
                / entries.len().max(1) as f32;
            let mut total_tuning_work = WorkCounters::default();
            let mut total_test_work = WorkCounters::default();
            let mut total_tuning_modeled = 0.0f64;
            let mut total_test_modeled = 0.0f64;
            let mut total_wall = 0.0f64;
            let mut peak_rss = 0u64;
            let mut any_degen = false;
            for e in entries {
                total_tuning_work = add_work_counters(total_tuning_work, e.tuning_work);
                total_test_work = add_work_counters(total_test_work, e.test_work);
                total_tuning_modeled += e.tuning_modeled_work;
                total_test_modeled += e.test_modeled_work;
                total_wall += e.total_wall_secs;
                peak_rss = peak_rss.max(e.peak_rss_bytes);
                any_degen |= e.readout_audit.is_degenerate();
            }
            let total_combined_work = add_work_counters(total_tuning_work, total_test_work);
            arm_spreads.push(ArmSpread {
                arm_name: arm_name.clone(),
                n_seeds: entries.len(),
                mean_test_accuracy: mean_acc,
                variance_test_accuracy: var_acc,
                std_error_test_accuracy: se_acc,
                min_test_accuracy: min_acc,
                max_test_accuracy: max_acc,
                mean_activity_sparsity: mean_sparsity,
                total_tuning_work,
                total_tuning_modeled_work: total_tuning_modeled,
                total_test_work,
                total_test_modeled_work: total_test_modeled,
                total_combined_work,
                total_combined_modeled_work: total_tuning_modeled + total_test_modeled,
                total_wall_secs: total_wall,
                peak_rss_bytes: peak_rss,
                any_degenerate_readout: any_degen,
            });
        }

        let ceiling_health = match (local_arm_name, reference_arm_name) {
            (Some(local), Some(reference)) => {
                let local_s = arm_spreads.iter().find(|a| a.arm_name == local);
                let ref_s = arm_spreads.iter().find(|a| a.arm_name == reference);
                match (local_s, ref_s) {
                    (Some(l), Some(r)) => Some(CeilingHealth::evaluate(
                        r.mean_test_accuracy,
                        l.mean_test_accuracy,
                        chance,
                    )),
                    _ => None,
                }
            }
            _ => None,
        };

        let work_parity = match (local_arm_name, reference_arm_name) {
            (Some(local), Some(reference)) => {
                let local_s = arm_spreads.iter().find(|a| a.arm_name == local);
                let ref_s = arm_spreads.iter().find(|a| a.arm_name == reference);
                match (local_s, ref_s) {
                    (Some(l), Some(r)) => {
                        let denom = l
                            .total_tuning_modeled_work
                            .max(r.total_tuning_modeled_work)
                            .max(1e-12);
                        let rel = (l.total_tuning_modeled_work - r.total_tuning_modeled_work).abs()
                            / denom;
                        Some(WorkParityReport {
                            local_arm: local.to_string(),
                            reference_arm: reference.to_string(),
                            local_tuning_work: l.total_tuning_modeled_work,
                            reference_tuning_work: r.total_tuning_modeled_work,
                            local_total_work: l.total_combined_modeled_work,
                            reference_total_work: r.total_combined_modeled_work,
                            relative_diff: rel,
                            tolerance: schedule.work_parity_tolerance,
                            parity_ok: rel <= schedule.work_parity_tolerance,
                        })
                    }
                    _ => None,
                }
            }
            _ => None,
        };

        Self {
            suite_name: suite_name.into(),
            config_hash: config_hash.into(),
            protocol_version,
            schedule,
            arm_ledgers,
            arm_spreads,
            ceiling_health,
            work_parity,
        }
    }

    /// Render a structured markdown tuning ledger section suitable for embedding
    /// in any suite report.
    pub fn render_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str(&format!(
            "## Work-budgeted successive halving ledger ({})\n\n",
            self.suite_name
        ));
        md.push_str(&format!(
            "- protocol version: `{}`\n\
             - config hash: `{}`\n\
             - rungs: `{:?}` (min initial rung budget: `{}`)\n\
             - halving factor: `{}`\n\
             - per-arm tuning modeled work cap: `{:.1}` (software work proxy, **not hardware energy**)\n\
             - work parity tolerance: `{:.3}`\n",
            self.protocol_version,
            self.config_hash,
            self.schedule.rungs,
            self.schedule.min_initial_rung_budget,
            self.schedule.halving_factor,
            self.schedule.work_budget_cap,
            self.schedule.work_parity_tolerance,
        ));
        if let Some(health) = self.ceiling_health {
            md.push_str(&format!("- ceiling health: **{}**\n", health.label()));
        }
        if let Some(parity) = &self.work_parity {
            md.push_str(&format!(
                "- cumulative tuning work parity (`{}` vs `{}`): {:.1} vs {:.1} (rel diff {:.4}, tol {:.3}, within_tol={})\n",
                parity.local_arm,
                parity.reference_arm,
                parity.local_tuning_work,
                parity.reference_tuning_work,
                parity.relative_diff,
                parity.tolerance,
                parity.parity_ok,
            ));
        }
        md.push('\n');

        md.push_str("### Multi-seed test spread & cumulative modeled work\n\n");
        md.push_str(
            "| arm | seeds | mean test acc | SE | min..max | activity sparsity | tuning work | total work | wall (s) | peak RSS (B) | degenerate |\n\
             |---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|\n",
        );
        for s in &self.arm_spreads {
            md.push_str(&format!(
                "| `{}` | {} | {:.4} | {:.4} | {:.4}..{:.4} | {:.4} | {:.1} | {:.1} | {:.6} | {} | {} |\n",
                s.arm_name,
                s.n_seeds,
                s.mean_test_accuracy,
                s.std_error_test_accuracy,
                s.min_test_accuracy,
                s.max_test_accuracy,
                s.mean_activity_sparsity,
                s.total_tuning_modeled_work,
                s.total_combined_modeled_work,
                s.total_wall_secs,
                s.peak_rss_bytes,
                s.any_degenerate_readout,
            ));
        }
        md.push('\n');

        md.push_str("### Per-seed rung trace & held-out readout audit\n\n");
        md.push_str(
            "| seed | arm | rung | budget | cfg_idx | config | val_acc | promoted | cum_work | wall (s) | peak RSS (B) |\n\
             |---:|---|---:|---:|---:|---|---:|---|---:|---:|---:|\n",
        );
        for ledger in &self.arm_ledgers {
            for rung in &ledger.rungs {
                for cand in &rung.candidates {
                    md.push_str(&format!(
                        "| {} | `{}` | {} | {} | {} | `{}` | {:.4} | {} | {:.1} | {:.6} | {} |\n",
                        ledger.seed,
                        ledger.arm_name,
                        rung.rung_index,
                        rung.rung_budget,
                        cand.config_index,
                        cand.config_label,
                        cand.val_accuracy,
                        cand.promoted,
                        cand.cumulative_modeled_work,
                        cand.wall_secs,
                        cand.peak_rss_bytes,
                    ));
                }
            }
        }
        md.push('\n');

        md.push_str(ReadoutAudit::markdown_header());
        md.push('\n');
        for ledger in &self.arm_ledgers {
            let row_label = format!(
                "{} (seed={}, winner={})",
                ledger.arm_name, ledger.seed, ledger.winner_label
            );
            md.push_str(&ledger.readout_audit.markdown_row(&row_label));
            md.push('\n');
        }
        md.push('\n');
        md
    }
}

/// Deterministic work-budgeted successive halving tuner.
#[derive(Clone, Debug, Default)]
pub struct WorkBudgetedHalvingTuner;

impl WorkBudgetedHalvingTuner {
    pub fn new() -> Self {
        Self
    }

    /// Run deterministic successive halving for one arm on one seed's [`NestedSplit`].
    ///
    /// - Evaluates candidates strictly on `(split.inner_train, split.val)`.
    /// - Enforces `cumulative_modeled_work <= schedule.work_budget_cap` using
    ///   `estimate_work_fn` before each candidate evaluation and `WorkCounters`
    ///   returned by `eval_rung_fn`.
    /// - Breaks validation-accuracy ties deterministically by ascending `config_index`.
    /// - Evaluates the winning configuration **once** on `(split.full_train, split.test)`.
    #[allow(clippy::too_many_arguments)]
    pub fn tune_arm<T, C, FEst, FEval, FTest>(
        &self,
        arm_name: impl Into<String>,
        seed: u64,
        candidates: &[(String, C)],
        schedule: &HalvingSchedule,
        split: &NestedSplit<T>,
        mut estimate_work_fn: FEst,
        mut eval_rung_fn: FEval,
        mut eval_test_fn: FTest,
    ) -> ArmTuningLedger
    where
        FEst: FnMut(usize, &C, usize, usize) -> f64,
        FEval: FnMut(usize, &C, usize, &[T], &[T]) -> CandidateEval,
        FTest: FnMut(usize, &C, usize, &[T], &[T]) -> TestEval,
    {
        schedule.validate();
        assert!(
            !candidates.is_empty(),
            "WorkBudgetedHalvingTuner requires at least one candidate configuration"
        );

        let arm_name = arm_name.into();
        let mut active: Vec<usize> = (0..candidates.len()).collect();
        let mut rungs_out: Vec<RungRecord> = Vec::with_capacity(schedule.rungs.len());
        let mut tuning_work = WorkCounters::default();
        let mut cumulative_modeled_work = 0.0f64;
        let mut total_wall_secs = 0.0f64;
        let mut peak_rss = measure_peak_rss_bytes();

        let mut best_overall: Option<(usize, usize, f32)> = None; // (config_idx, budget, val_acc)

        for (rung_index, &rung_budget) in schedule.rungs.iter().enumerate() {
            if active.is_empty() {
                break;
            }
            let mut records: Vec<CandidateRungRecord> = Vec::new();
            let mut stopped_by_work_cap = false;

            for &cfg_idx in &active {
                let (ref label, ref cfg) = candidates[cfg_idx];
                let est_work = estimate_work_fn(cfg_idx, cfg, rung_budget, split.inner_train.len());
                assert!(
                    est_work.is_finite() && est_work >= 0.0,
                    "estimated work must be finite and non-negative"
                );
                if cumulative_modeled_work + est_work > schedule.work_budget_cap + 1e-9 {
                    stopped_by_work_cap = true;
                    break;
                }

                let rss0 = measure_peak_rss_bytes();
                let t0 = Instant::now();
                let eval = eval_rung_fn(cfg_idx, cfg, rung_budget, &split.inner_train, &split.val);
                let wall_secs = t0.elapsed().as_secs_f64();
                let rss1 = measure_peak_rss_bytes().max(rss0);
                peak_rss = peak_rss.max(rss1);
                total_wall_secs += wall_secs;

                let modeled = Metrics::total_work(eval.work, schedule.work_costs);
                tuning_work = add_work_counters(tuning_work, eval.work);
                cumulative_modeled_work += modeled;

                records.push(CandidateRungRecord {
                    config_index: cfg_idx,
                    config_label: label.clone(),
                    val_accuracy: eval.val_accuracy,
                    work: eval.work,
                    modeled_work: modeled,
                    cumulative_modeled_work,
                    wall_secs,
                    peak_rss_bytes: rss1,
                    activity_sparsity: eval.activity_sparsity,
                    promoted: false,
                });

                if cumulative_modeled_work >= schedule.work_budget_cap {
                    stopped_by_work_cap = true;
                    break;
                }
            }

            if records.is_empty() {
                assert!(
                    best_overall.is_some(),
                    "work_budget_cap ({:.1}) is too small to evaluate even one candidate at initial rung {}",
                    schedule.work_budget_cap,
                    rung_budget
                );
                rungs_out.push(RungRecord {
                    rung_index,
                    rung_budget,
                    candidates: records,
                    promoted_indices: Vec::new(),
                    stopped_by_work_cap: true,
                });
                break;
            }

            // Deterministic ranking: higher validation accuracy first (NaN lowest),
            // ties broken strictly by ascending config_index (GC3).
            let mut ranked_positions: Vec<usize> = (0..records.len()).collect();
            ranked_positions.sort_by(|&a, &b| {
                cmp_val_acc_desc(records[a].val_accuracy, records[b].val_accuracy)
                    .then_with(|| records[a].config_index.cmp(&records[b].config_index))
            });

            let best_pos = ranked_positions[0];
            best_overall = Some((
                records[best_pos].config_index,
                rung_budget,
                records[best_pos].val_accuracy,
            ));

            let is_last_rung = rung_index + 1 == schedule.rungs.len() || stopped_by_work_cap;
            let n_promote = if is_last_rung {
                1
            } else {
                records.len().div_ceil(schedule.halving_factor).max(1)
            };

            let mut promoted_indices = Vec::with_capacity(n_promote);
            for &pos in ranked_positions.iter().take(n_promote) {
                records[pos].promoted = true;
                promoted_indices.push(records[pos].config_index);
            }

            rungs_out.push(RungRecord {
                rung_index,
                rung_budget,
                candidates: records,
                promoted_indices: promoted_indices.clone(),
                stopped_by_work_cap,
            });

            if is_last_rung {
                break;
            }
            active = promoted_indices;
        }

        let (winner_index, winner_budget, _) =
            best_overall.expect("at least one candidate must be evaluated");
        let (ref winner_label, ref winner_cfg) = candidates[winner_index];

        // Single final evaluation of the winning configuration on the held-out test split.
        let rss0 = measure_peak_rss_bytes();
        let t0 = Instant::now();
        let test_eval = eval_test_fn(
            winner_index,
            winner_cfg,
            winner_budget,
            &split.full_train,
            &split.test,
        );
        let test_wall_secs = t0.elapsed().as_secs_f64();
        let rss1 = measure_peak_rss_bytes().max(rss0);
        peak_rss = peak_rss.max(rss1);
        total_wall_secs += test_wall_secs;

        let test_modeled_work = Metrics::total_work(test_eval.work, schedule.work_costs);
        let total_work = add_work_counters(tuning_work, test_eval.work);
        let total_modeled_work = cumulative_modeled_work + test_modeled_work;

        ArmTuningLedger {
            arm_name,
            seed,
            work_budget_cap: schedule.work_budget_cap,
            rungs: rungs_out,
            winner_index,
            winner_label: winner_label.clone(),
            winner_budget,
            tuning_work,
            tuning_modeled_work: cumulative_modeled_work,
            test_work: test_eval.work,
            test_modeled_work,
            total_work,
            total_modeled_work,
            total_wall_secs,
            peak_rss_bytes: peak_rss,
            test_accuracy: test_eval.test_accuracy,
            activity_sparsity: test_eval.activity_sparsity,
            readout_audit: test_eval.readout_audit,
        }
    }
}

/// Compare validation accuracies descending, placing NaN strictly below finite values.
#[inline]
fn cmp_val_acc_desc(a: f32, b: f32) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => b.total_cmp(&a),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn dummy_audit(acc: f32) -> ReadoutAudit {
        let n = 60usize;
        let correct = (acc * n as f32).round() as usize;
        let mut preds = Vec::with_capacity(n);
        let mut truths = Vec::with_capacity(n);
        let mut probe = StimulusProbe::new();
        for i in 0..n {
            let y = i % 2 == 0;
            let p = if i < correct { y } else { !y };
            truths.push(y);
            preds.push(p);
            probe.observe_f32(&[i as f32, if y { 1.0 } else { 0.0 }]);
        }
        ReadoutAudit::new(&preds, &truths, Some(&probe))
    }

    #[test]
    fn bit_exact_determinism_across_repeated_same_seed_runs() {
        let train_pool: Vec<usize> = (0..40).collect();
        let test_pool: Vec<usize> = (100..160).collect();
        let schedule = HalvingSchedule {
            rungs: vec![10, 20, 40],
            min_initial_rung_budget: 10,
            halving_factor: 2,
            work_budget_cap: 50_000.0,
            work_costs: WorkCosts::unit(),
            val_fraction: 0.25,
            work_parity_tolerance: 0.15,
        };
        let candidates: Vec<(String, f32)> = vec![
            ("lr=0.01".into(), 0.01),
            ("lr=0.05".into(), 0.05),
            ("lr=0.10".into(), 0.10),
            ("lr=0.20".into(), 0.20),
        ];

        let run_once = || {
            let split = NestedSplit::from_train_test(&train_pool, &test_pool, 0.25, 42);
            WorkBudgetedHalvingTuner::new().tune_arm(
                "local",
                42,
                &candidates,
                &schedule,
                &split,
                |_idx, _cfg, budget, n_train| (budget * n_train * 10) as f64,
                |idx, cfg, budget, inner_train, val| {
                    let score = 0.5 + (*cfg * 2.0).min(0.4) + (budget as f32 * 0.001)
                        - (idx as f32 * 0.0001)
                        + (val.len() as f32 * 1e-6);
                    CandidateEval {
                        val_accuracy: score.min(1.0),
                        work: WorkCounters {
                            source_spikes: (budget * inner_train.len()) as u64,
                            synaptic_deliveries: (budget * inner_train.len() * 4) as u64,
                            cell_updates: (budget * inner_train.len() * 3) as u64,
                            plasticity_updates: (budget * inner_train.len() * 2) as u64,
                        },
                        activity_sparsity: 0.05,
                    }
                },
                |_idx, _cfg, budget, full_train, test| TestEval {
                    test_accuracy: 0.85,
                    work: WorkCounters {
                        source_spikes: (budget * full_train.len()) as u64,
                        synaptic_deliveries: (budget * (full_train.len() + test.len()) * 4) as u64,
                        cell_updates: (budget * full_train.len() * 3) as u64,
                        plasticity_updates: (budget * full_train.len() * 2) as u64,
                    },
                    activity_sparsity: 0.05,
                    readout_audit: dummy_audit(0.85),
                },
            )
        };

        let a = run_once();
        let b = run_once();
        assert_eq!(a.winner_index, b.winner_index);
        assert_eq!(a.winner_budget, b.winner_budget);
        assert_eq!(a.test_accuracy.to_bits(), b.test_accuracy.to_bits());
        assert_eq!(a.tuning_work, b.tuning_work);
        assert_eq!(a.test_work, b.test_work);
        assert_eq!(a.total_work, b.total_work);
        assert_eq!(a.rungs.len(), b.rungs.len());
        for (ra, rb) in a.rungs.iter().zip(b.rungs.iter()) {
            assert_eq!(ra.promoted_indices, rb.promoted_indices);
            assert_eq!(ra.stopped_by_work_cap, rb.stopped_by_work_cap);
            for (ca, cb) in ra.candidates.iter().zip(rb.candidates.iter()) {
                assert_eq!(ca.config_index, cb.config_index);
                assert_eq!(ca.val_accuracy.to_bits(), cb.val_accuracy.to_bits());
                assert_eq!(ca.work, cb.work);
                assert_eq!(ca.promoted, cb.promoted);
            }
        }
    }

    #[test]
    fn zero_test_set_leakage_and_single_test_evaluation() {
        let train_pool: Vec<usize> = (0..40).collect();
        let test_pool: Vec<usize> = (1000..1060).collect();
        let split = NestedSplit::from_train_test(&train_pool, &test_pool, 0.25, 99);

        // Verify disjointness of inner_train, val, and test.
        for x in &split.inner_train {
            assert!(!split.val.contains(x));
            assert!(!split.test.contains(x));
        }
        for x in &split.val {
            assert!(!split.test.contains(x));
        }
        assert_eq!(split.inner_train.len() + split.val.len(), train_pool.len());

        let schedule = HalvingSchedule {
            rungs: vec![5, 10],
            min_initial_rung_budget: 5,
            halving_factor: 2,
            work_budget_cap: 100_000.0,
            work_costs: WorkCosts::unit(),
            val_fraction: 0.25,
            work_parity_tolerance: 0.15,
        };
        let candidates: Vec<(String, usize)> = vec![("c0".into(), 0), ("c1".into(), 1)];
        let test_eval_calls = Cell::new(0usize);

        let ledger = WorkBudgetedHalvingTuner::new().tune_arm(
            "arm",
            99,
            &candidates,
            &schedule,
            &split,
            |_i, _c, b, n| (b * n) as f64,
            |idx, _c, b, inner_train, val| {
                // Tuning rungs must NEVER see any element from test_pool (>= 1000).
                assert!(inner_train.iter().all(|&x| x < 1000));
                assert!(val.iter().all(|&x| x < 1000));
                CandidateEval {
                    val_accuracy: if idx == 1 { 0.80 } else { 0.60 },
                    work: WorkCounters {
                        cell_updates: (b * inner_train.len()) as u64,
                        ..WorkCounters::default()
                    },
                    activity_sparsity: 0.04,
                }
            },
            |idx, _c, _b, _full_train, test| {
                test_eval_calls.set(test_eval_calls.get() + 1);
                assert_eq!(idx, 1, "only winning config may be evaluated on test");
                assert_eq!(test, test_pool.as_slice());
                TestEval {
                    test_accuracy: 0.82,
                    work: WorkCounters {
                        cell_updates: test.len() as u64,
                        ..WorkCounters::default()
                    },
                    activity_sparsity: 0.04,
                    readout_audit: dummy_audit(0.82),
                }
            },
        );
        assert_eq!(test_eval_calls.get(), 1);
        assert_eq!(ledger.winner_index, 1);
    }

    #[test]
    fn strict_cumulative_work_cap_enforcement() {
        let train_pool: Vec<usize> = (0..20).collect();
        let test_pool: Vec<usize> = (100..160).collect();
        let split = NestedSplit::from_train_test(&train_pool, &test_pool, 0.25, 7);
        // Each candidate at rung 10 costs 100 work; cap = 250 allows only 2 candidates.
        let schedule = HalvingSchedule {
            rungs: vec![10, 20, 40],
            min_initial_rung_budget: 10,
            halving_factor: 2,
            work_budget_cap: 250.0,
            work_costs: WorkCosts::unit(),
            val_fraction: 0.25,
            work_parity_tolerance: 0.15,
        };
        let candidates: Vec<(String, usize)> = (0..4).map(|i| (format!("c{i}"), i)).collect();

        let ledger = WorkBudgetedHalvingTuner::new().tune_arm(
            "capped",
            7,
            &candidates,
            &schedule,
            &split,
            |_i, _c, b, _n| (b * 10) as f64,
            |idx, _c, b, _tr, _va| CandidateEval {
                val_accuracy: 0.55 + idx as f32 * 0.05,
                work: WorkCounters {
                    cell_updates: (b * 10) as u64,
                    ..WorkCounters::default()
                },
                activity_sparsity: 0.02,
            },
            |_idx, _c, _b, _tr, _te| TestEval {
                test_accuracy: 0.70,
                work: WorkCounters {
                    cell_updates: 50,
                    ..WorkCounters::default()
                },
                activity_sparsity: 0.02,
                readout_audit: dummy_audit(0.70),
            },
        );

        assert!(
            ledger.tuning_modeled_work <= schedule.work_budget_cap,
            "tuning work {:.1} exceeded cap {:.1}",
            ledger.tuning_modeled_work,
            schedule.work_budget_cap
        );
        assert_eq!(ledger.rungs.len(), 1);
        assert!(ledger.rungs[0].stopped_by_work_cap);
        assert_eq!(ledger.rungs[0].candidates.len(), 2);
        assert_eq!(ledger.tuning_modeled_work, 200.0);
    }

    #[test]
    fn deterministic_tie_breaking_by_config_index_and_nan_handling() {
        let train_pool: Vec<usize> = (0..20).collect();
        let test_pool: Vec<usize> = (100..160).collect();
        let split = NestedSplit::from_train_test(&train_pool, &test_pool, 0.25, 11);
        let schedule = HalvingSchedule {
            rungs: vec![10, 20],
            min_initial_rung_budget: 10,
            halving_factor: 2,
            work_budget_cap: 10_000.0,
            work_costs: WorkCosts::unit(),
            val_fraction: 0.25,
            work_parity_tolerance: 0.15,
        };
        let candidates: Vec<(String, usize)> = (0..4).map(|i| (format!("c{i}"), i)).collect();

        // Candidate 0 returns NaN; candidates 1, 2, 3 all tie at 0.75.
        // Deterministic tie-breaking must promote [1, 2] on rung 0 and pick 1 as winner on rung 1.
        let ledger = WorkBudgetedHalvingTuner::new().tune_arm(
            "tie-test",
            11,
            &candidates,
            &schedule,
            &split,
            |_i, _c, b, _n| b as f64,
            |idx, _c, b, _tr, _va| CandidateEval {
                val_accuracy: if idx == 0 { f32::NAN } else { 0.75 },
                work: WorkCounters {
                    cell_updates: b as u64,
                    ..WorkCounters::default()
                },
                activity_sparsity: 0.03,
            },
            |idx, _c, _b, _tr, _te| TestEval {
                test_accuracy: 0.75,
                work: WorkCounters {
                    cell_updates: (idx + 1) as u64,
                    ..WorkCounters::default()
                },
                activity_sparsity: 0.03,
                readout_audit: dummy_audit(0.75),
            },
        );

        assert_eq!(ledger.rungs[0].promoted_indices, vec![1, 2]);
        assert_eq!(ledger.rungs[1].promoted_indices, vec![1]);
        assert_eq!(ledger.winner_index, 1);
    }

    #[test]
    #[should_panic(expected = "below preregistered min_initial_rung_budget")]
    fn min_initial_rung_budget_guard_rejects_premature_halving() {
        let schedule = HalvingSchedule {
            rungs: vec![2, 10, 40],
            min_initial_rung_budget: 10,
            halving_factor: 2,
            work_budget_cap: 10_000.0,
            work_costs: WorkCosts::unit(),
            val_fraction: 0.25,
            work_parity_tolerance: 0.15,
        };
        schedule.validate();
    }

    #[test]
    fn suite_ledger_reports_work_parity_and_ceiling_health() {
        let schedule = HalvingSchedule {
            rungs: vec![10, 20],
            min_initial_rung_budget: 10,
            halving_factor: 2,
            work_budget_cap: 1_000.0,
            work_costs: WorkCosts::unit(),
            val_fraction: 0.25,
            work_parity_tolerance: 0.15,
        };
        let make_ledger = |arm: &str, seed: u64, acc: f32, work: u64| ArmTuningLedger {
            arm_name: arm.into(),
            seed,
            work_budget_cap: 1_000.0,
            rungs: vec![RungRecord {
                rung_index: 0,
                rung_budget: 10,
                candidates: vec![CandidateRungRecord {
                    config_index: 0,
                    config_label: "lr=0.05".into(),
                    val_accuracy: acc,
                    work: WorkCounters {
                        cell_updates: work,
                        ..WorkCounters::default()
                    },
                    modeled_work: work as f64,
                    cumulative_modeled_work: work as f64,
                    wall_secs: 0.001,
                    peak_rss_bytes: 1024,
                    activity_sparsity: 0.05,
                    promoted: true,
                }],
                promoted_indices: vec![0],
                stopped_by_work_cap: false,
            }],
            winner_index: 0,
            winner_label: "lr=0.05".into(),
            winner_budget: 10,
            tuning_work: WorkCounters {
                cell_updates: work,
                ..WorkCounters::default()
            },
            tuning_modeled_work: work as f64,
            test_work: WorkCounters {
                cell_updates: 100,
                ..WorkCounters::default()
            },
            test_modeled_work: 100.0,
            total_work: WorkCounters {
                cell_updates: work + 100,
                ..WorkCounters::default()
            },
            total_modeled_work: (work + 100) as f64,
            total_wall_secs: 0.002,
            peak_rss_bytes: 1024,
            test_accuracy: acc,
            activity_sparsity: 0.05,
            readout_audit: dummy_audit(acc),
        };

        let suite = SuiteTuningLedger::build(
            "test-suite",
            "test-hash-0001",
            30,
            schedule,
            vec![
                make_ledger("local", 1, 0.80, 900),
                make_ledger("gradient", 1, 0.90, 950),
            ],
            Some("local"),
            Some("gradient"),
            0.5,
        );
        assert_eq!(suite.ceiling_health, Some(CeilingHealth::Ok));
        let parity = suite.work_parity.as_ref().expect("parity report");
        assert!(parity.parity_ok);
        let md = suite.render_markdown();
        assert!(md.contains("Work-budgeted successive halving ledger"));
        assert!(md.contains("not hardware energy"));
        assert!(md.contains("local"));
        assert!(md.contains("gradient"));
    }
}
