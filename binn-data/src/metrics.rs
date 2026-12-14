//! Metrics (U12): work-per-accuracy, forgetting, sparsity, overlap.
//!
//! Efficiency accounting follows v7 F5 / v8 U12: **synaptic events × fan-out
//! including per-event overhead**, never a linear-in-activity estimate.

use binn_core::{OpBucket, OpLedger};

use crate::encoder::CellId;

/// Citation for the default 45 nm CMOS AC/MAC energy proxy profile.
pub const HOROWITZ_2014_CITATION: &str =
    "Horowitz, M. (2014). Computing's Energy Problem (and what we can do about it). IEEE ISSCC 2014, doi:10.1109/ISSCC.2014.6757323";

/// Mandatory disclosure attached to every modeled energy proxy estimate.
pub const ENERGY_PROXY_DISCLOSURE: &str =
    "Software AC/MAC energy proxy (Horowitz ISSCC 2014 45 nm CMOS); excludes SRAM/DRAM data-movement, routing fabric, and control overhead; disclose alongside measured wall_secs and peak_rss_bytes.";

/// Disjoint operation counters for auditable efficiency accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkCounters {
    pub source_spikes: u64,
    pub synaptic_deliveries: u64,
    pub cell_updates: u64,
    pub plasticity_updates: u64,
}

impl WorkCounters {
    /// Legacy adapter from a single-phase [`OpBucket`].
    ///
    /// Maps `routing_events -> source_spikes`, `ac_ops + mac_ops -> synaptic_deliveries`,
    /// `cell_updates -> cell_updates`, and `plasticity_updates -> plasticity_updates`.
    #[inline]
    pub const fn from_op_bucket(bucket: OpBucket) -> Self {
        Self {
            source_spikes: bucket.routing_events,
            synaptic_deliveries: bucket.ac_ops.saturating_add(bucket.mac_ops),
            cell_updates: bucket.cell_updates,
            plasticity_updates: bucket.plasticity_updates,
        }
    }

    /// Legacy adapter from a cumulative [`OpLedger`] (`train + inference`).
    #[inline]
    pub fn from_op_ledger(ledger: &OpLedger) -> Self {
        Self::from_op_bucket(ledger.total())
    }
}

/// Measured or calibrated cost per operation in a disclosed common unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkCosts {
    pub routing: f64,
    pub delivery: f64,
    pub cell_update: f64,
    pub plasticity_update: f64,
}

impl WorkCosts {
    /// Unit-cost reference; real reports should additionally disclose wall time.
    pub const fn unit() -> Self {
        Self {
            routing: 1.0,
            delivery: 1.0,
            cell_update: 1.0,
            plasticity_update: 1.0,
        }
    }
}

/// F5 activity≠compute disclosure: event work vs naive activity-scaled proxy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivityComputeAccount {
    /// Modeled event work from disjoint counters.
    pub event_work: f64,
    /// Naive proxy `n_cells × activity_sparsity` (active-cell count as work).
    pub naive_activity_work: f64,
    /// `event_work / max(naive_activity_work, ε)` — ≫1 means activity understates compute.
    pub work_vs_activity_ratio: f64,
    /// Activity sparsity used for the naive proxy.
    pub activity_sparsity: f32,
    /// Population size used for the naive proxy.
    pub n_cells: usize,
}

/// Stateless metric helpers used by the lab harness and unit tests.
#[derive(Clone, Copy, Debug, Default)]
pub struct Metrics;

impl Metrics {
    /// Auditable modeled work from disjoint counters.
    pub fn total_work(counts: WorkCounters, costs: WorkCosts) -> f64 {
        for cost in [
            costs.routing,
            costs.delivery,
            costs.cell_update,
            costs.plasticity_update,
        ] {
            assert!(
                cost.is_finite() && cost >= 0.0,
                "costs must be finite and non-negative"
            );
        }
        counts.source_spikes as f64 * costs.routing
            + counts.synaptic_deliveries as f64 * costs.delivery
            + counts.cell_updates as f64 * costs.cell_update
            + counts.plasticity_updates as f64 * costs.plasticity_update
    }

    /// Modeled work per unit accuracy. Reports must accompany this proxy with
    /// measured wall-clock time and peak memory rather than calling it energy.
    pub fn work_per_accuracy(counts: WorkCounters, costs: WorkCosts, accuracy: f64) -> f64 {
        assert!(
            accuracy.is_finite() && accuracy > 0.0,
            "accuracy must be > 0"
        );
        Self::total_work(counts, costs) / accuracy
    }

    /// **Incorrect** linear-in-activity estimate — kept only so tests / reports
    /// can contrast F5-honest work against the naive figure.
    #[inline]
    pub fn naive_linear_activity_work(dense_ops: f64, activity_fraction: f64) -> f64 {
        assert!((0.0..=1.0).contains(&activity_fraction));
        dense_ops * activity_fraction
    }

    /// F5: contrast event-counter work against a naive `n_cells × activity` proxy.
    ///
    /// Engineering accounting only — not a biology claim and not a G2 reopen.
    pub fn activity_compute_account(
        counts: WorkCounters,
        costs: WorkCosts,
        n_cells: usize,
        activity_sparsity: f32,
    ) -> ActivityComputeAccount {
        assert!(
            (0.0..=1.0).contains(&activity_sparsity),
            "activity_sparsity must be in [0, 1]"
        );
        let event_work = Self::total_work(counts, costs);
        let naive_activity_work = n_cells as f64 * f64::from(activity_sparsity);
        let work_vs_activity_ratio = event_work / naive_activity_work.max(1e-12);
        ActivityComputeAccount {
            event_work,
            naive_activity_work,
            work_vs_activity_ratio,
            activity_sparsity,
            n_cells,
        }
    }

    /// F5 adapter accepting a canonical [`OpLedger`] directly.
    pub fn activity_compute_account_from_ledger(
        ledger: &OpLedger,
        costs: WorkCosts,
        n_cells: usize,
        activity_sparsity: f32,
    ) -> ActivityComputeAccount {
        Self::activity_compute_account(
            WorkCounters::from_op_ledger(ledger),
            costs,
            n_cells,
            activity_sparsity,
        )
    }

    /// Relative forgetting: `(acc_initial − acc_after) / acc_initial`.
    ///
    /// Returns `0` when `acc_initial ≤ 0`. Clamped to `[0, 1]`.
    pub fn forgetting(acc_initial: f64, acc_after: f64) -> f64 {
        if acc_initial <= 0.0 {
            return 0.0;
        }
        ((acc_initial - acc_after) / acc_initial).clamp(0.0, 1.0)
    }

    /// Activity sparsity `active / population` (GC7 field name: activity_sparsity).
    ///
    /// Returns `0` when `population == 0`.
    pub fn sparsity(active: usize, population: usize) -> f32 {
        if population == 0 {
            return 0.0;
        }
        assert!(active <= population, "active exceeds population");
        active as f32 / population as f32
    }

    /// Jaccard overlap of two assemblies (cell-id sets): `|A ∩ B| / |A ∪ B|`.
    ///
    /// Empty∪empty → `0`. Duplicate ids within a side are ignored.
    pub fn overlap(a: &[CellId], b: &[CellId]) -> f32 {
        let mut aa: Vec<CellId> = a.to_vec();
        let mut bb: Vec<CellId> = b.to_vec();
        aa.sort_unstable();
        aa.dedup();
        bb.sort_unstable();
        bb.dedup();
        if aa.is_empty() && bb.is_empty() {
            return 0.0;
        }
        let mut i = 0usize;
        let mut j = 0usize;
        let mut inter = 0usize;
        while i < aa.len() && j < bb.len() {
            match aa[i].cmp(&bb[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    inter += 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        let union = aa.len() + bb.len() - inter;
        inter as f32 / union as f32
    }
}

/// Hardware AC/MAC energy proxy model anchored on Horowitz (ISSCC 2014) 45 nm CMOS.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyModel {
    pub name: &'static str,
    pub process_node_nm: u32,
    pub precision: &'static str,
    /// Picojoules per accumulate (add-only) operation.
    pub pj_per_ac: f64,
    /// Picojoules per multiply-accumulate operation.
    pub pj_per_mac: f64,
    pub citation: &'static str,
    /// Always `true`: software op-count proxy, never measured hardware power.
    pub is_proxy: bool,
}

/// Phase-separated energy proxy estimate (in picojoules).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyEstimate {
    pub model_name: &'static str,
    pub train_pj: f64,
    pub inference_pj: f64,
    pub total_pj: f64,
    pub proxy_disclosure: &'static str,
}

const ENERGY_MODEL_REGISTRY: [EnergyModel; 3] = [
    EnergyModel::horowitz_45nm_fp32(),
    EnergyModel::horowitz_45nm_fp16(),
    EnergyModel::horowitz_45nm_int8(),
];

impl Default for EnergyModel {
    fn default() -> Self {
        Self::horowitz_45nm_fp32()
    }
}

impl EnergyModel {
    /// Default 45 nm CMOS FP32 profile: 0.9 pJ/AC, 4.6 pJ/MAC (0.9 add + 3.7 mult).
    pub const fn horowitz_45nm_fp32() -> Self {
        Self {
            name: "horowitz_45nm_fp32",
            process_node_nm: 45,
            precision: "FP32",
            pj_per_ac: 0.9,
            pj_per_mac: 4.6,
            citation: HOROWITZ_2014_CITATION,
            is_proxy: true,
        }
    }

    /// Sensitivity profile: 45 nm CMOS FP16 (0.4 pJ add, 1.5 pJ MAC = 0.4 + 1.1).
    pub const fn horowitz_45nm_fp16() -> Self {
        Self {
            name: "horowitz_45nm_fp16",
            process_node_nm: 45,
            precision: "FP16",
            pj_per_ac: 0.4,
            pj_per_mac: 1.5,
            citation: HOROWITZ_2014_CITATION,
            is_proxy: true,
        }
    }

    /// Sensitivity profile: 45 nm CMOS INT8 (0.03 pJ add, 0.23 pJ MAC = 0.03 + 0.20).
    pub const fn horowitz_45nm_int8() -> Self {
        Self {
            name: "horowitz_45nm_int8",
            process_node_nm: 45,
            precision: "INT8",
            pj_per_ac: 0.03,
            pj_per_mac: 0.23,
            citation: HOROWITZ_2014_CITATION,
            is_proxy: true,
        }
    }

    /// All registered energy proxy profiles.
    pub fn registry() -> &'static [EnergyModel] {
        &ENERGY_MODEL_REGISTRY
    }

    /// Look up a registered profile by name.
    pub fn by_name(name: &str) -> Option<&'static EnergyModel> {
        ENERGY_MODEL_REGISTRY.iter().find(|m| m.name == name)
    }

    /// Modeled AC/MAC energy proxy (pJ) for a single [`OpBucket`].
    #[inline]
    pub fn energy_pj(&self, bucket: &OpBucket) -> f64 {
        assert!(
            self.pj_per_ac.is_finite()
                && self.pj_per_ac >= 0.0
                && self.pj_per_mac.is_finite()
                && self.pj_per_mac >= 0.0,
            "energy model costs must be finite and non-negative"
        );
        bucket.ac_ops as f64 * self.pj_per_ac + bucket.mac_ops as f64 * self.pj_per_mac
    }

    /// Phase-separated energy proxy estimate for an [`OpLedger`].
    pub fn estimate_ledger(&self, ledger: &OpLedger) -> EnergyEstimate {
        let train_pj = self.energy_pj(&ledger.train);
        let inference_pj = self.energy_pj(&ledger.inference);
        EnergyEstimate {
            model_name: self.name,
            train_pj,
            inference_pj,
            total_pj: train_pj + inference_pj,
            proxy_disclosure: ENERGY_PROXY_DISCLOSURE,
        }
    }
}

/// Normal-approximation 95% confidence interval over multi-seed observations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfidenceInterval {
    pub mean: f64,
    pub lower_95: f64,
    pub upper_95: f64,
    pub n: usize,
}

impl ConfidenceInterval {
    /// Compute mean and 95% CI (`mean ± 1.96 * sd / sqrt(n)`).
    pub fn from_slice(values: &[f64]) -> Self {
        let n = values.len();
        if n == 0 {
            return Self {
                mean: 0.0,
                lower_95: 0.0,
                upper_95: 0.0,
                n: 0,
            };
        }
        let mean = values.iter().sum::<f64>() / n as f64;
        if n == 1 {
            return Self {
                mean,
                lower_95: mean,
                upper_95: mean,
                n: 1,
            };
        }
        let var = values
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / (n - 1) as f64;
        let se = (var / n as f64).sqrt();
        let half = 1.959_963_984_540_054 * se;
        Self {
            mean,
            lower_95: mean - half,
            upper_95: mean + half,
            n,
        }
    }
}

/// Preregistered Gate G5 Pareto criteria for one benchmark task.
#[derive(Clone, Debug, PartialEq)]
pub struct ParetoGateConfig {
    pub task_name: String,
    /// Chance-level accuracy for disclosure (e.g. `0.5` for binary, `0.05` for 20-class SHD).
    pub chance_accuracy: f64,
    /// Minimum required mean accuracy for both candidate and baseline to be considered non-chance.
    pub min_non_chance_accuracy: f64,
    /// Maximum allowed accuracy drop relative to the parameter-matched backprop baseline:
    /// requires `mean(candidate_acc - baseline_acc) >= -max_accuracy_loss`.
    pub max_accuracy_loss: f64,
    /// Strict inference energy-ratio threshold (`candidate_inf_pj / baseline_inf_pj < threshold`).
    pub max_inference_energy_ratio: f64,
    /// Minimum seed count for a scientific verdict.
    pub min_seeds: usize,
    /// When `true` (e.g. C1 diagnostic control), the task can never yield `ParetoVerdict::Pass`.
    pub diagnostic_control_only: bool,
}

/// Paired candidate-vs-baseline measurements for one seed on one task.
#[derive(Clone, Debug, PartialEq)]
pub struct ParetoSeedObservation {
    pub seed: u64,
    pub candidate_accuracy: f64,
    pub baseline_accuracy: f64,
    pub candidate_ledger: OpLedger,
    pub baseline_ledger: OpLedger,
    pub candidate_params: usize,
    pub baseline_params: usize,
    pub candidate_wall_secs: f64,
    pub baseline_wall_secs: f64,
    pub candidate_peak_rss_bytes: u64,
    pub baseline_peak_rss_bytes: u64,
    pub activity_sparsity: f32,
}

/// Gate G5 Pareto evaluation verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParetoVerdict {
    /// Cleared non-chance floor, Pareto accuracy-loss bar, and strict inference energy ratio.
    Pass,
    /// Task accuracy failed the preregistered non-chance floor (e.g. chance-level C1).
    FailChance,
    /// Candidate accuracy fell below `baseline_accuracy - max_accuracy_loss`.
    FailAccuracyLoss,
    /// Candidate inference energy proxy did not strictly beat the baseline threshold.
    FailEnergyRatio,
    /// Fewer seeds than `min_seeds`.
    InsufficientSeeds,
    /// Labeled diagnostic control (never eligible for Gate G5 PASS).
    DiagnosticControlOnly,
}

impl ParetoVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::FailChance => "FAIL_CHANCE",
            Self::FailAccuracyLoss => "FAIL_ACCURACY_LOSS",
            Self::FailEnergyRatio => "FAIL_ENERGY_RATIO",
            Self::InsufficientSeeds => "INSUFFICIENT_SEEDS",
            Self::DiagnosticControlOnly => "DIAGNOSTIC_CONTROL",
        }
    }

    pub const fn is_pass(self) -> bool {
        matches!(self, Self::Pass)
    }
}

/// Sensitivity check for one registered [`EnergyModel`] profile.
#[derive(Clone, Debug, PartialEq)]
pub struct ParetoSensitivityRow {
    pub profile_name: &'static str,
    pub precision: &'static str,
    pub inference_energy_ratio: ConfidenceInterval,
    pub candidate_inference_pj_mean: f64,
    pub baseline_inference_pj_mean: f64,
    pub energy_ratio_pass: bool,
}

/// Multi-seed Gate G5 Pareto evaluation result for one task.
#[derive(Clone, Debug, PartialEq)]
pub struct ParetoGateResult {
    pub task_name: String,
    pub verdict: ParetoVerdict,
    pub model_name: &'static str,
    pub proxy_disclosure: &'static str,
    pub candidate_accuracy: ConfidenceInterval,
    pub baseline_accuracy: ConfidenceInterval,
    pub accuracy_delta: ConfidenceInterval,
    pub inference_energy_ratio: ConfidenceInterval,
    pub candidate_wall_secs: ConfidenceInterval,
    pub baseline_wall_secs: ConfidenceInterval,
    pub candidate_peak_rss_bytes: ConfidenceInterval,
    pub baseline_peak_rss_bytes: ConfidenceInterval,
    pub mean_activity_sparsity: f64,
    pub mean_candidate_train_pj: f64,
    pub mean_candidate_inference_pj: f64,
    pub mean_baseline_train_pj: f64,
    pub mean_baseline_inference_pj: f64,
    pub sensitivity: Vec<ParetoSensitivityRow>,
}

/// Multi-seed evaluator for Gate G5 Pareto efficiency.
#[derive(Clone, Copy, Debug, Default)]
pub struct ParetoGateEvaluator;

impl ParetoGateEvaluator {
    /// Evaluate paired candidate-vs-baseline seed observations under `model`
    /// and compute sensitivity rows across all profiles in [`EnergyModel::registry`].
    pub fn evaluate(
        config: &ParetoGateConfig,
        observations: &[ParetoSeedObservation],
        model: &EnergyModel,
    ) -> ParetoGateResult {
        let cand_accs: Vec<f64> = observations.iter().map(|o| o.candidate_accuracy).collect();
        let base_accs: Vec<f64> = observations.iter().map(|o| o.baseline_accuracy).collect();
        let acc_deltas: Vec<f64> = observations
            .iter()
            .map(|o| o.candidate_accuracy - o.baseline_accuracy)
            .collect();
        let cand_walls: Vec<f64> = observations.iter().map(|o| o.candidate_wall_secs).collect();
        let base_walls: Vec<f64> = observations.iter().map(|o| o.baseline_wall_secs).collect();
        let cand_rss: Vec<f64> = observations
            .iter()
            .map(|o| o.candidate_peak_rss_bytes as f64)
            .collect();
        let base_rss: Vec<f64> = observations
            .iter()
            .map(|o| o.baseline_peak_rss_bytes as f64)
            .collect();

        let mut cand_train_pjs = Vec::with_capacity(observations.len());
        let mut cand_inf_pjs = Vec::with_capacity(observations.len());
        let mut base_train_pjs = Vec::with_capacity(observations.len());
        let mut base_inf_pjs = Vec::with_capacity(observations.len());
        let mut ratios = Vec::with_capacity(observations.len());

        for obs in observations {
            let c_est = model.estimate_ledger(&obs.candidate_ledger);
            let b_est = model.estimate_ledger(&obs.baseline_ledger);
            cand_train_pjs.push(c_est.train_pj);
            cand_inf_pjs.push(c_est.inference_pj);
            base_train_pjs.push(b_est.train_pj);
            base_inf_pjs.push(b_est.inference_pj);
            let ratio = if b_est.inference_pj > 0.0 {
                c_est.inference_pj / b_est.inference_pj
            } else {
                f64::INFINITY
            };
            ratios.push(ratio);
        }

        let candidate_accuracy = ConfidenceInterval::from_slice(&cand_accs);
        let baseline_accuracy = ConfidenceInterval::from_slice(&base_accs);
        let accuracy_delta = ConfidenceInterval::from_slice(&acc_deltas);
        let inference_energy_ratio = ConfidenceInterval::from_slice(&ratios);
        let candidate_wall_secs = ConfidenceInterval::from_slice(&cand_walls);
        let baseline_wall_secs = ConfidenceInterval::from_slice(&base_walls);
        let candidate_peak_rss_bytes = ConfidenceInterval::from_slice(&cand_rss);
        let baseline_peak_rss_bytes = ConfidenceInterval::from_slice(&base_rss);

        let mean_activity_sparsity = if observations.is_empty() {
            0.0
        } else {
            observations
                .iter()
                .map(|o| f64::from(o.activity_sparsity))
                .sum::<f64>()
                / observations.len() as f64
        };

        let mean_of = |v: &[f64]| {
            if v.is_empty() {
                0.0
            } else {
                v.iter().sum::<f64>() / v.len() as f64
            }
        };

        let sensitivity: Vec<ParetoSensitivityRow> = EnergyModel::registry()
            .iter()
            .map(|profile| {
                let mut prof_ratios = Vec::with_capacity(observations.len());
                let mut prof_c_inf = Vec::with_capacity(observations.len());
                let mut prof_b_inf = Vec::with_capacity(observations.len());
                for obs in observations {
                    let c_pj = profile.energy_pj(&obs.candidate_ledger.inference);
                    let b_pj = profile.energy_pj(&obs.baseline_ledger.inference);
                    prof_c_inf.push(c_pj);
                    prof_b_inf.push(b_pj);
                    let r = if b_pj > 0.0 {
                        c_pj / b_pj
                    } else {
                        f64::INFINITY
                    };
                    prof_ratios.push(r);
                }
                let ci = ConfidenceInterval::from_slice(&prof_ratios);
                let energy_ratio_pass = !observations.is_empty()
                    && ci.mean.is_finite()
                    && ci.mean < config.max_inference_energy_ratio;
                ParetoSensitivityRow {
                    profile_name: profile.name,
                    precision: profile.precision,
                    inference_energy_ratio: ci,
                    candidate_inference_pj_mean: mean_of(&prof_c_inf),
                    baseline_inference_pj_mean: mean_of(&prof_b_inf),
                    energy_ratio_pass,
                }
            })
            .collect();

        let verdict = if config.diagnostic_control_only {
            ParetoVerdict::DiagnosticControlOnly
        } else if observations.len() < config.min_seeds.max(1) {
            ParetoVerdict::InsufficientSeeds
        } else if candidate_accuracy.mean < config.min_non_chance_accuracy
            || baseline_accuracy.mean < config.min_non_chance_accuracy
        {
            ParetoVerdict::FailChance
        } else if accuracy_delta.mean + 1e-12 < -config.max_accuracy_loss {
            ParetoVerdict::FailAccuracyLoss
        } else if !inference_energy_ratio.mean.is_finite()
            || inference_energy_ratio.mean >= config.max_inference_energy_ratio
        {
            ParetoVerdict::FailEnergyRatio
        } else {
            ParetoVerdict::Pass
        };

        ParetoGateResult {
            task_name: config.task_name.clone(),
            verdict,
            model_name: model.name,
            proxy_disclosure: ENERGY_PROXY_DISCLOSURE,
            candidate_accuracy,
            baseline_accuracy,
            accuracy_delta,
            inference_energy_ratio,
            candidate_wall_secs,
            baseline_wall_secs,
            candidate_peak_rss_bytes,
            baseline_peak_rss_bytes,
            mean_activity_sparsity,
            mean_candidate_train_pj: mean_of(&cand_train_pjs),
            mean_candidate_inference_pj: mean_of(&cand_inf_pjs),
            mean_baseline_train_pj: mean_of(&base_train_pjs),
            mean_baseline_inference_pj: mean_of(&base_inf_pjs),
            sensitivity,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_per_accuracy_includes_per_event_overhead() {
        let counts = WorkCounters {
            source_spikes: 1_000,
            synaptic_deliveries: 10_000,
            cell_updates: 10_000,
            plasticity_updates: 500,
        };
        let costs = WorkCosts {
            routing: 4.0,
            delivery: 1.0,
            cell_update: 0.5,
            plasticity_update: 2.0,
        };
        let acc = 0.5;
        let honest = Metrics::work_per_accuracy(counts, costs, acc);
        let expected = (4_000.0 + 10_000.0 + 5_000.0 + 1_000.0) / acc;
        assert!((honest - expected).abs() < 1e-9);

        let activity = 0.02;
        let dense_ops = counts.synaptic_deliveries as f64 / activity;
        let naive = Metrics::naive_linear_activity_work(dense_ops, activity);
        let honest_work = Metrics::total_work(counts, costs);
        assert!((naive - counts.synaptic_deliveries as f64).abs() < 1e-9);
        assert!(honest_work > naive);
    }

    #[test]
    fn f5_activity_compute_account_shows_event_overhead() {
        let counts = WorkCounters {
            source_spikes: 100,
            synaptic_deliveries: 800,
            cell_updates: 800,
            plasticity_updates: 0,
        };
        let acct = Metrics::activity_compute_account(counts, WorkCosts::unit(), 10_000, 0.02);
        // naive ≈ 10000 * 0.02 (f32→f64 may not be bit-exact 200)
        assert!((acct.naive_activity_work - 200.0).abs() < 1e-3);
        // event = 100 + 800 + 800 = 1700
        assert!((acct.event_work - 1700.0).abs() < 1e-9);
        assert!(acct.work_vs_activity_ratio > 8.0);
    }

    #[test]
    fn forgetting_and_sparsity_and_overlap() {
        assert!((Metrics::forgetting(0.9, 0.6) - (0.3 / 0.9)).abs() < 1e-12);
        assert_eq!(Metrics::forgetting(0.0, 0.5), 0.0);
        assert!((Metrics::sparsity(2, 100) - 0.02).abs() < 1e-6);

        let a = [1u32, 2, 3, 3];
        let b = [2u32, 3, 4];
        // ∩={2,3} ∪={1,2,3,4} → 0.5
        assert!((Metrics::overlap(&a, &b) - 0.5).abs() < 1e-6);
        assert_eq!(Metrics::overlap(&[], &[]), 0.0);
    }

    #[test]
    fn horowitz_45nm_energy_model_and_registry() {
        let fp32 = EnergyModel::default();
        assert_eq!(fp32.name, "horowitz_45nm_fp32");
        assert!((fp32.pj_per_ac - 0.9).abs() < 1e-12);
        assert!((fp32.pj_per_mac - 4.6).abs() < 1e-12);
        assert!(fp32.is_proxy);

        let mut ledger = OpLedger::new();
        ledger.record_ac(binn_core::Phase::Train, 1_000);
        ledger.record_mac(binn_core::Phase::Train, 500);
        ledger.record_ac(binn_core::Phase::Inference, 200);
        ledger.record_mac(binn_core::Phase::Inference, 100);

        let est = fp32.estimate_ledger(&ledger);
        assert!((est.train_pj - (1_000.0 * 0.9 + 500.0 * 4.6)).abs() < 1e-9);
        assert!((est.inference_pj - (200.0 * 0.9 + 100.0 * 4.6)).abs() < 1e-9);
        assert!((est.total_pj - (est.train_pj + est.inference_pj)).abs() < 1e-9);
        assert!(est.proxy_disclosure.contains("Horowitz"));

        assert_eq!(EnergyModel::registry().len(), 3);
        assert!(EnergyModel::by_name("horowitz_45nm_fp16").is_some());
        assert!(EnergyModel::by_name("horowitz_45nm_int8").is_some());
        assert!(EnergyModel::by_name("unknown").is_none());
    }

    #[test]
    fn work_counters_adapter_preserves_f5_accounting() {
        let mut ledger = OpLedger::new();
        ledger.record_routing(binn_core::Phase::Train, 60);
        ledger.record_routing(binn_core::Phase::Inference, 40);
        ledger.record_ac(binn_core::Phase::Train, 500);
        ledger.record_mac(binn_core::Phase::Inference, 300);
        ledger.record_cell_update(binn_core::Phase::Train, 400);
        ledger.record_cell_update(binn_core::Phase::Inference, 400);

        let wc = WorkCounters::from_op_ledger(&ledger);
        assert_eq!(wc.source_spikes, 100);
        assert_eq!(wc.synaptic_deliveries, 800);
        assert_eq!(wc.cell_updates, 800);
        assert_eq!(wc.plasticity_updates, 0);

        let acct =
            Metrics::activity_compute_account_from_ledger(&ledger, WorkCosts::unit(), 10_000, 0.02);
        assert!((acct.event_work - 1700.0).abs() < 1e-9);
    }

    #[test]
    fn pareto_gate_evaluator_enforces_chance_accuracy_and_energy_bars() {
        let make_obs = |seed: u64, c_acc: f64, b_acc: f64, c_ac: u64, b_mac: u64| {
            let mut c_ledger = OpLedger::new();
            c_ledger.record_ac(binn_core::Phase::Inference, c_ac);
            let mut b_ledger = OpLedger::new();
            b_ledger.record_mac(binn_core::Phase::Inference, b_mac);
            ParetoSeedObservation {
                seed,
                candidate_accuracy: c_acc,
                baseline_accuracy: b_acc,
                candidate_ledger: c_ledger,
                baseline_ledger: b_ledger,
                candidate_params: 1000,
                baseline_params: 1000,
                candidate_wall_secs: 0.01,
                baseline_wall_secs: 0.02,
                candidate_peak_rss_bytes: 1_000_000,
                baseline_peak_rss_bytes: 1_200_000,
                activity_sparsity: 0.05,
            }
        };

        let cfg = ParetoGateConfig {
            task_name: "test_task".into(),
            chance_accuracy: 0.5,
            min_non_chance_accuracy: 0.70,
            max_accuracy_loss: 0.02,
            max_inference_energy_ratio: 1.0,
            min_seeds: 2,
            diagnostic_control_only: false,
        };
        let model = EnergyModel::horowitz_45nm_fp32();

        // 1. Pass case: non-chance, within 0.02 loss, strict energy win (1000*0.9=900 vs 1000*4.6=4600)
        let pass_obs = vec![
            make_obs(1, 0.89, 0.90, 1000, 1000),
            make_obs(2, 0.90, 0.91, 1000, 1000),
        ];
        let res = ParetoGateEvaluator::evaluate(&cfg, &pass_obs, &model);
        assert_eq!(res.verdict, ParetoVerdict::Pass);
        assert!(res.inference_energy_ratio.mean < 0.25);
        assert_eq!(res.sensitivity.len(), 3);

        // 2. Chance rejection
        let chance_obs = vec![
            make_obs(1, 0.50, 0.51, 1000, 1000),
            make_obs(2, 0.49, 0.50, 1000, 1000),
        ];
        let res_chance = ParetoGateEvaluator::evaluate(&cfg, &chance_obs, &model);
        assert_eq!(res_chance.verdict, ParetoVerdict::FailChance);

        // 3. Accuracy loss rejection
        let loss_obs = vec![
            make_obs(1, 0.80, 0.90, 1000, 1000),
            make_obs(2, 0.81, 0.91, 1000, 1000),
        ];
        let res_loss = ParetoGateEvaluator::evaluate(&cfg, &loss_obs, &model);
        assert_eq!(res_loss.verdict, ParetoVerdict::FailAccuracyLoss);

        // 4. Energy ratio rejection
        let energy_obs = vec![
            make_obs(1, 0.90, 0.90, 10_000, 1000),
            make_obs(2, 0.91, 0.90, 10_000, 1000),
        ];
        let res_energy = ParetoGateEvaluator::evaluate(&cfg, &energy_obs, &model);
        assert_eq!(res_energy.verdict, ParetoVerdict::FailEnergyRatio);

        // 5. Diagnostic control can never pass
        let mut diag_cfg = cfg.clone();
        diag_cfg.diagnostic_control_only = true;
        let res_diag = ParetoGateEvaluator::evaluate(&diag_cfg, &pass_obs, &model);
        assert_eq!(res_diag.verdict, ParetoVerdict::DiagnosticControlOnly);
    }
}
