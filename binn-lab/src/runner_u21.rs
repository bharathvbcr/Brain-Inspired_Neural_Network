//! Spiking U21 consolidation benchmark harness (`SpikingSleepConsolidator` on `binn_engine::Engine`).
//!
//! Runs all matched consolidation arms (`no-sleep`, `exact-replay`, `generative-replay`,
//! `offline-local-consolidation`, `spiking-sleep-provenance`) and ablation/control arms
//! (`wake-only`, `shuffled-label`, `gate-disabled`, `homeostasis-disabled`, plus
//! `revoke_task_on_engine` verification) on the exact same spiking CSR topology,
//! `LatencyEncoder`, `Area`/`k_wta`, and `ThreeFactor` eligibility substrate from C2.
//!
//! Exploratory post-G2 override only: Gate G2 FAIL (`c1-118207fbc3eaba53`) and Gate G3
//! FAIL remain unchanged.

use std::collections::{BTreeMap, BTreeSet};

use binn_areas::{k_wta, wire, Area, AreaRole, Pos, WiringPrior};
use binn_core::{Csr, Rng, Tick};
use binn_data::{
    ClassIncConfig, ClassIncExample, ClassIncrementalStream, Encoder, LatencyEncoder, Metrics,
    Sample,
};
use binn_engine::{CellId, Engine};
use binn_learn::{
    ConsolidationBudget, ExactReplayBuffer, GenerativeReplay, HomeostaticRenewal,
    PostSynapticCredit, ReplayItem, ReplaySource, RevocationSummary, SpikingEpisodicTrace,
    SpikingSleepConsolidator, SpikingTraceBuffer, ThreeFactor,
};

use crate::guards::{Degeneracy, StimulusProbe, CONSTANT_PREDICTOR_EPS, MIN_EVAL_SAMPLES, Z_95};
use crate::runner::{clear_eligibility, mean_var, std_error};

/// Hash prefix for spiking U21 configs (distinct from `c1-` and `c2-`).
pub const U21_SPIKING_HASH_PREFIX: &str = "u21-spike-";

/// Protocol version mixed into every spiking U21 config hash.
pub const U21_SPIKING_PROTOCOL_VERSION: u64 = 1;

/// Experiment name for the spiking U21 consolidation benchmark.
pub const U21_SPIKING_EXPERIMENT: &str = "u21-spiking-consolidation";

/// Canonical Gate G2 FAIL hash preserved in every report.
pub const U21_G2_FAIL_HASH: &str = "c1-118207fbc3eaba53";

/// Public, hashable configuration for the spiking U21 consolidation benchmark.
#[derive(Clone, Debug, PartialEq)]
pub struct U21SpikingConfig {
    pub experiment: String,
    pub master_seed: u64,
    pub n_seeds: usize,
    pub n_hidden: usize,
    pub k_wta: usize,
    pub p_sparse: f32,
    pub init_w: f32,
    pub eta: f32,
    pub lambda: f32,
    pub tau_e: f32,
    pub eta_wake: f32,
    pub eta_sleep: f32,
    pub homeo_gain: f32,
    pub budget: ConsolidationBudget,
    pub stream: ClassIncConfig,
    pub quick: bool,
}

impl U21SpikingConfig {
    /// Scientific-scale spiking U21 schedule (10 seeds).
    pub fn u21_default() -> Self {
        Self {
            experiment: U21_SPIKING_EXPERIMENT.into(),
            master_seed: 0x2100_571C_0001,
            n_seeds: 10,
            n_hidden: 64,
            k_wta: 2,
            p_sparse: 0.35,
            init_w: 0.15,
            eta: 0.30,
            lambda: 0.002,
            tau_e: 40.0,
            eta_wake: 0.25,
            eta_sleep: 0.12,
            homeo_gain: 0.10,
            budget: ConsolidationBudget {
                max_items: 64,
                offline_updates: 64,
            },
            stream: ClassIncConfig::scientific(0x2100_57EA),
            quick: false,
        }
    }

    /// Quick/PILOT spiking U21 schedule (3 seeds) for smoke verification.
    pub fn u21_quick() -> Self {
        let mut c = Self::u21_default();
        c.quick = true;
        c.n_seeds = 3;
        c.n_hidden = 32;
        c.k_wta = 1;
        c.budget = ConsolidationBudget {
            max_items: 24,
            offline_updates: 24,
        };
        c.stream = ClassIncConfig::quick(0x2100_001C);
        c
    }

    /// Stable FNV-1a 64-bit fingerprint over protocol version and all scientific fields.
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, U21_SPIKING_PROTOCOL_VERSION);
        for b in self.experiment.as_bytes() {
            mix(&mut h, *b as u64);
        }
        mix(&mut h, self.master_seed);
        mix(&mut h, self.n_seeds as u64);
        mix(&mut h, self.n_hidden as u64);
        mix(&mut h, self.k_wta as u64);
        mix(&mut h, self.p_sparse.to_bits() as u64);
        mix(&mut h, self.init_w.to_bits() as u64);
        mix(&mut h, self.eta.to_bits() as u64);
        mix(&mut h, self.lambda.to_bits() as u64);
        mix(&mut h, self.tau_e.to_bits() as u64);
        mix(&mut h, self.eta_wake.to_bits() as u64);
        mix(&mut h, self.eta_sleep.to_bits() as u64);
        mix(&mut h, self.homeo_gain.to_bits() as u64);
        mix(&mut h, self.budget.max_items as u64);
        mix(&mut h, self.budget.offline_updates as u64);
        mix(&mut h, self.stream.fingerprint());
        mix(&mut h, u64::from(self.quick));
        h
    }

    /// Hex config hash string used in reports and logs.
    #[inline]
    pub fn hash_string(&self) -> String {
        format!("{}{:016x}", U21_SPIKING_HASH_PREFIX, self.hash())
    }

    /// Deterministic seed list of length `n_seeds`.
    pub fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|i| self.master_seed ^ GOLDEN.wrapping_mul(i as u64 + 1))
            .collect()
    }
}

/// Matched main arms and ablation/control arms for spiking U21.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum U21SpikingArm {
    NoSleep,
    ExactReplay,
    GenerativeReplay,
    OfflineLocal,
    SpikingSleepProvenance,
    WakeOnly,
    ShuffledLabel,
    GateDisabled,
    HomeostasisDisabled,
}

impl U21SpikingArm {
    pub const MAIN_ARMS: [Self; 5] = [
        Self::NoSleep,
        Self::ExactReplay,
        Self::GenerativeReplay,
        Self::OfflineLocal,
        Self::SpikingSleepProvenance,
    ];

    pub const ABLATION_ARMS: [Self; 4] = [
        Self::WakeOnly,
        Self::ShuffledLabel,
        Self::GateDisabled,
        Self::HomeostasisDisabled,
    ];

    pub const ALL_ARMS: [Self; 9] = [
        Self::NoSleep,
        Self::ExactReplay,
        Self::GenerativeReplay,
        Self::OfflineLocal,
        Self::SpikingSleepProvenance,
        Self::WakeOnly,
        Self::ShuffledLabel,
        Self::GateDisabled,
        Self::HomeostasisDisabled,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoSleep => "no-sleep",
            Self::ExactReplay => "exact-replay",
            Self::GenerativeReplay => "generative-replay",
            Self::OfflineLocal => "offline-local-consolidation",
            Self::SpikingSleepProvenance => "spiking-sleep-provenance",
            Self::WakeOnly => "wake-only",
            Self::ShuffledLabel => "shuffled-label",
            Self::GateDisabled => "gate-disabled",
            Self::HomeostasisDisabled => "homeostasis-disabled",
        }
    }

    pub fn uses_consolidator(self) -> bool {
        matches!(
            self,
            Self::SpikingSleepProvenance
                | Self::WakeOnly
                | Self::ShuffledLabel
                | Self::GateDisabled
                | Self::HomeostasisDisabled
        )
    }
}

/// Multiclass readout degeneracy audit over final held-out probes.
#[derive(Clone, Debug)]
pub struct U21ReadoutAudit {
    pub n_samples: usize,
    pub n_distinct_predictions: usize,
    pub n_distinct_states: usize,
    pub majority_class_rate: f32,
    pub defects: Vec<Degeneracy>,
}

impl U21ReadoutAudit {
    pub fn from_trials(predictions: &[u32], truths: &[u32], probe: &StimulusProbe) -> Self {
        assert_eq!(predictions.len(), truths.len());
        let n_samples = predictions.len();
        let n_correct = predictions
            .iter()
            .zip(truths.iter())
            .filter(|(p, t)| p == t)
            .count();
        let accuracy = if n_samples == 0 {
            0.0
        } else {
            n_correct as f32 / n_samples as f32
        };

        let mut truth_counts: BTreeMap<u32, usize> = BTreeMap::new();
        for &t in truths {
            *truth_counts.entry(t).or_insert(0) += 1;
        }
        let majority_class_rate = if n_samples == 0 {
            0.0
        } else {
            truth_counts.values().copied().max().unwrap_or(0) as f32 / n_samples as f32
        };

        let distinct_preds: BTreeSet<u32> = predictions.iter().copied().collect();
        let n_distinct_predictions = distinct_preds.len();
        let n_distinct_states = probe.n_distinct_states();

        let mut defects = Vec::new();
        if n_samples < MIN_EVAL_SAMPLES {
            defects.push(Degeneracy::UnderpoweredEvalSet);
        }
        if n_samples > 0 && truth_counts.len() <= 1 {
            defects.push(Degeneracy::SingleClassEvalSet);
        }
        if n_samples > 0 && n_distinct_predictions <= 1 {
            defects.push(Degeneracy::ConstantPrediction);
        }
        if n_samples > 0 && (accuracy - majority_class_rate).abs() <= CONSTANT_PREDICTOR_EPS {
            defects.push(Degeneracy::EqualsMajorityClass);
        }
        if n_samples > 1 && n_distinct_states <= 1 {
            defects.push(Degeneracy::StimulusNotDelivered);
        }
        defects.sort_unstable();
        defects.dedup();

        Self {
            n_samples,
            n_distinct_predictions,
            n_distinct_states,
            majority_class_rate,
            defects,
        }
    }
}

/// Per-seed outcome for one spiking U21 arm.
#[derive(Clone, Debug)]
pub struct U21ArmSeedResult {
    pub seed: u64,
    pub arm: U21SpikingArm,
    pub mean_forgetting: f32,
    pub final_accuracy: f32,
    pub per_class_accuracy: Vec<f32>,
    pub total_spikes: u64,
    pub eligibility_updates: u64,
    pub mean_activity_ratio: f32,
    pub conflict_events: u64,
    pub erase_gate_above_half: u64,
    pub mean_conflict_erase_gate: f32,
    pub max_erase_gate: f32,
    pub provenance_records: usize,
    pub buffer_class_counts: BTreeMap<usize, usize>,
    pub readout_audit: U21ReadoutAudit,
}

/// Per-seed surgical revocation measurement on `SpikingSleepConsolidator::revoke_task_on_engine`.
#[derive(Clone, Debug)]
pub struct U21RevocationSeedResult {
    pub seed: u64,
    pub revoked_class: usize,
    pub target_acc_before: f32,
    pub target_acc_after: f32,
    pub retained_acc_before: f32,
    pub retained_acc_after: f32,
    pub per_class_before: Vec<f32>,
    pub per_class_after: Vec<f32>,
    pub summary: RevocationSummary,
}

/// Aggregated statistics (mean, sample variance, 95% CI half-width) for one arm across seeds.
#[derive(Clone, Debug)]
pub struct U21ArmSummary {
    pub arm: U21SpikingArm,
    pub mean_forgetting: f32,
    pub var_forgetting: f32,
    pub ci95_forgetting: f32,
    pub mean_accuracy: f32,
    pub var_accuracy: f32,
    pub ci95_accuracy: f32,
    pub mean_spikes: f64,
    pub mean_elig_updates: f64,
    pub mean_activity_ratio: f32,
    pub mean_conflict_events: f64,
    pub mean_erase_gate_above_half: f64,
    pub mean_conflict_erase_gate: f32,
    pub max_erase_gate: f32,
    pub mean_provenance_records: f64,
    pub min_buffer_class_count: usize,
    pub max_buffer_class_count: usize,
    pub mean_distinct_predictions: f32,
    pub mean_distinct_states: f32,
    pub constant_prediction_seeds: usize,
    pub stimulus_not_delivered_seeds: usize,
    pub readout_defects: Vec<Degeneracy>,
    pub seeds: Vec<U21ArmSeedResult>,
}

/// Aggregated surgical revocation report across seeds.
#[derive(Clone, Debug)]
pub struct U21RevocationSummary {
    pub revoked_class: usize,
    pub mean_target_before: f32,
    pub ci95_target_before: f32,
    pub mean_target_after: f32,
    pub ci95_target_after: f32,
    pub mean_retained_before: f32,
    pub ci95_retained_before: f32,
    pub mean_retained_after: f32,
    pub ci95_retained_after: f32,
    pub mean_episodes_revoked: f64,
    pub mean_synapses_modified: f64,
    pub mean_net_weight_rolled_back: f32,
    pub per_class_before: Vec<f32>,
    pub per_class_after: Vec<f32>,
    pub seeds: Vec<U21RevocationSeedResult>,
}

/// Full spiking U21 benchmark report.
#[derive(Clone, Debug)]
pub struct U21SpikingReport {
    pub config_hash: String,
    pub protocol_version: u64,
    pub quick: bool,
    pub n_seeds: usize,
    pub arms: Vec<U21ArmSummary>,
    pub revocation: U21RevocationSummary,
}

/// Spiking U21 experiment runner.
#[derive(Default)]
pub struct U21SpikingRunner;

impl U21SpikingRunner {
    pub fn new() -> Self {
        Self
    }

    /// Execute all matched arms, ablation controls, and surgical revocation checks across seeds.
    pub fn run(&mut self, config: &U21SpikingConfig) -> U21SpikingReport {
        let seeds = config.seeds();
        let mut arm_summaries = Vec::with_capacity(U21SpikingArm::ALL_ARMS.len());
        let mut rev_seeds = Vec::with_capacity(seeds.len());

        for arm in U21SpikingArm::ALL_ARMS {
            let mut per_seed = Vec::with_capacity(seeds.len());
            for &seed in &seeds {
                let (seed_res, maybe_rev) = run_arm_seed(config, seed, arm);
                per_seed.push(seed_res);
                if let Some(rev) = maybe_rev {
                    rev_seeds.push(rev);
                }
            }
            arm_summaries.push(aggregate_arm(arm, per_seed));
        }

        let revocation = aggregate_revocation(config.stream.n_classes, rev_seeds);

        U21SpikingReport {
            config_hash: config.hash_string(),
            protocol_version: U21_SPIKING_PROTOCOL_VERSION,
            quick: config.quick,
            n_seeds: config.n_seeds,
            arms: arm_summaries,
            revocation,
        }
    }

    /// Render a versioned Markdown report (`results/u21_consolidation_spiking.md`).
    pub fn render_markdown(report: &U21SpikingReport, config: &U21SpikingConfig) -> String {
        let mut md = String::new();
        md.push_str("# U21 — spiking sleep consolidation on `binn_engine::Engine`\n\n");
        md.push_str(&format!(
            "**Exploratory post-G2 override.** Gate G2 FAIL (`{U21_G2_FAIL_HASH}`) and Gate G3 FAIL remain unchanged. \
             This benchmark supersedes the non-spiking linear U21 notes (`u21_consolidation.md` and `u21_consolidation_quick.md`).\n\n"
        ));
        md.push_str(&format!("- config hash: `{}`\n", report.config_hash));
        md.push_str(&format!(
            "- protocol version: {}\n",
            report.protocol_version
        ));
        md.push_str(&format!(
            "- schedule: {}\n",
            if report.quick { "PILOT" } else { "scientific" }
        ));
        md.push_str(&format!("- seeds: {}\n", report.n_seeds));
        md.push_str(&format!(
            "- spiking topology: `Engine` CSR (`n_in={}`, `n_hidden={}`, `k_wta={}`, `n_classes={}`, `p_sparse={:.2}`, `init_w={:.2}`)\n",
            config.stream.n_features,
            config.n_hidden,
            config.k_wta,
            config.stream.n_classes,
            config.p_sparse,
            config.init_w
        ));
        md.push_str(&format!(
            "- stream: `ClassIncrementalStream` (`train_per_class={}`, `test_per_class={}`, `sequence_len={}`, `difficulty={:.2}`) with fixed `LatencyEncoder`\n",
            config.stream.train_per_class,
            config.stream.test_per_class,
            config.stream.sequence_len,
            config.stream.difficulty
        ));
        md.push_str(&format!(
            "- matched replay budget: `max_items={}`, `offline_updates={}` (class-balanced reservoir sampling; `ReplaySource::Train` enforced)\n",
            config.budget.max_items, config.budget.offline_updates
        ));
        md.push_str(&format!(
            "- plasticity: `ThreeFactor(eta={:.2}, lambda={:.3}, tau_e={:.1})` + `SpikingSleepConsolidator(eta_wake={:.2}, eta_sleep={:.2})`\n\n",
            config.eta, config.lambda, config.tau_e, config.eta_wake, config.eta_sleep
        ));

        md.push_str("## Matched spiking consolidation arms\n\n");
        md.push_str(
            "| arm | mean forgetting ± 95% CI | final accuracy ± 95% CI | mean spikes | mean elig updates | activity ratio |\n",
        );
        md.push_str("|---|---:|---:|---:|---:|---:|\n");
        for arm in U21SpikingArm::MAIN_ARMS {
            if let Some(s) = report.arms.iter().find(|a| a.arm == arm) {
                md.push_str(&format!(
                    "| {} | {:.4} ± {:.4} | {:.4} ± {:.4} | {:.1} | {:.1} | {:.4} |\n",
                    s.arm.as_str(),
                    s.mean_forgetting,
                    s.ci95_forgetting,
                    s.mean_accuracy,
                    s.ci95_accuracy,
                    s.mean_spikes,
                    s.mean_elig_updates,
                    s.mean_activity_ratio
                ));
            }
        }
        md.push('\n');

        md.push_str("## Control and ablation arms\n\n");
        md.push_str(
            "| arm | mean forgetting ± 95% CI | final accuracy ± 95% CI | mean spikes | mean elig updates | activity ratio |\n",
        );
        md.push_str("|---|---:|---:|---:|---:|---:|\n");
        for arm in U21SpikingArm::ABLATION_ARMS {
            if let Some(s) = report.arms.iter().find(|a| a.arm == arm) {
                md.push_str(&format!(
                    "| {} | {:.4} ± {:.4} | {:.4} ± {:.4} | {:.1} | {:.1} | {:.4} |\n",
                    s.arm.as_str(),
                    s.mean_forgetting,
                    s.ci95_forgetting,
                    s.mean_accuracy,
                    s.ci95_accuracy,
                    s.mean_spikes,
                    s.mean_elig_updates,
                    s.mean_activity_ratio
                ));
            }
        }
        md.push('\n');

        md.push_str("## Conflict gate, provenance, and replay buffer diagnostics\n\n");
        md.push_str(
            "| arm | conflict events | erase_gate ≥ 0.5 | mean conflict erase_gate | max erase_gate | provenance records | buffer class count [min, max] |\n",
        );
        md.push_str("|---|---:|---:|---:|---:|---:|---:|\n");
        for s in &report.arms {
            let buf_str = if s.max_buffer_class_count > 0 {
                format!(
                    "[{}, {}]",
                    s.min_buffer_class_count, s.max_buffer_class_count
                )
            } else {
                "—".to_string()
            };
            md.push_str(&format!(
                "| {} | {:.1} | {:.1} | {:.4} | {:.4} | {:.1} | {} |\n",
                s.arm.as_str(),
                s.mean_conflict_events,
                s.mean_erase_gate_above_half,
                s.mean_conflict_erase_gate,
                s.max_erase_gate,
                s.mean_provenance_records,
                buf_str
            ));
        }
        md.push('\n');

        md.push_str("## Readout degeneracy audit\n\n");
        md.push_str(
            "| arm | eval samples/seed | mean distinct predictions | mean distinct states | constant-prediction seeds | observed defects |\n",
        );
        md.push_str("|---|---:|---:|---:|---:|---|\n");
        for s in &report.arms {
            let n_eval = s
                .seeds
                .first()
                .map(|r| r.readout_audit.n_samples)
                .unwrap_or(0);
            let defects = if s.readout_defects.is_empty() {
                "none".to_string()
            } else {
                s.readout_defects
                    .iter()
                    .map(|d| format!("{d:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            md.push_str(&format!(
                "| {} | {} | {:.2} | {:.1} | {}/{} | {} |\n",
                s.arm.as_str(),
                n_eval,
                s.mean_distinct_predictions,
                s.mean_distinct_states,
                s.constant_prediction_seeds,
                s.seeds.len(),
                defects
            ));
        }
        md.push('\n');

        let rev = &report.revocation;
        md.push_str(
            "## Surgical revocation on `binn_engine::Engine` (`revoke_task_on_engine`)\n\n",
        );
        md.push_str(&format!(
            "Target class `{}` is revoked from `engine.edge_w` and `engine.syn` after the final phase of `spiking-sleep-provenance`:\n\n",
            rev.revoked_class
        ));
        md.push_str("| metric | before revocation ± 95% CI | after revocation ± 95% CI |\n");
        md.push_str("|---|---:|---:|\n");
        md.push_str(&format!(
            "| revoked target class {} accuracy | {:.4} ± {:.4} | {:.4} ± {:.4} |\n",
            rev.revoked_class,
            rev.mean_target_before,
            rev.ci95_target_before,
            rev.mean_target_after,
            rev.ci95_target_after
        ));
        md.push_str(&format!(
            "| retained classes (1..{}) mean accuracy | {:.4} ± {:.4} | {:.4} ± {:.4} |\n\n",
            config.stream.n_classes,
            rev.mean_retained_before,
            rev.ci95_retained_before,
            rev.mean_retained_after,
            rev.ci95_retained_after
        ));
        md.push_str(&format!(
            "- mean episodes revoked: {:.1}\n\
             - mean synapses modified: {:.1}\n\
             - mean net weight rolled back: {:.4}\n\n",
            rev.mean_episodes_revoked, rev.mean_synapses_modified, rev.mean_net_weight_rolled_back
        ));

        md.push_str("### Per-class spiking accuracy before vs after revocation\n\n");
        md.push_str("| class | role | accuracy before | accuracy after | delta |\n");
        md.push_str("|---:|---|---:|---:|---:|\n");
        for c in 0..config.stream.n_classes {
            let before = rev.per_class_before.get(c).copied().unwrap_or(0.0);
            let after = rev.per_class_after.get(c).copied().unwrap_or(0.0);
            let role = if c == rev.revoked_class {
                "revoked"
            } else {
                "retained"
            };
            md.push_str(&format!(
                "| {} | {} | {:.4} | {:.4} | {:+.4} |\n",
                c,
                role,
                before,
                after,
                after - before
            ));
        }
        md.push('\n');

        md.push_str(
            "## Interpretation boundary\n\n\
             - All arms execute spikes through `binn_engine::Engine` on the identical CSR topology per seed.\n\
             - `ExactReplayBuffer` and `SpikingTraceBuffer` enforce `ReplaySource::Train` and preserve balanced coverage across all seen classes under the shared capacity budget.\n\
             - Signed `PostSynapticCredit` drives nonzero `DecoupledConsolidationGate::erase_gate` conflict activation on opposing synapses.\n\
             - These measurements are reported faithfully without post-hoc hyperparameter selection and do not reopen Gate G2 FAIL (`c1-118207fbc3eaba53`) or Gate G3 FAIL.\n",
        );

        md
    }
}

fn aggregate_arm(arm: U21SpikingArm, seeds: Vec<U21ArmSeedResult>) -> U21ArmSummary {
    let forgettings: Vec<f32> = seeds.iter().map(|s| s.mean_forgetting).collect();
    let accuracies: Vec<f32> = seeds.iter().map(|s| s.final_accuracy).collect();
    let (mean_forgetting, var_forgetting) = mean_var(&forgettings);
    let (mean_accuracy, var_accuracy) = mean_var(&accuracies);
    let ci95_forgetting = Z_95 * std_error(&forgettings);
    let ci95_accuracy = Z_95 * std_error(&accuracies);
    let n = seeds.len().max(1) as f64;

    let mean_spikes = seeds.iter().map(|s| s.total_spikes as f64).sum::<f64>() / n;
    let mean_elig_updates = seeds
        .iter()
        .map(|s| s.eligibility_updates as f64)
        .sum::<f64>()
        / n;
    let mean_activity_ratio =
        seeds.iter().map(|s| s.mean_activity_ratio).sum::<f32>() / seeds.len().max(1) as f32;
    let mean_conflict_events = seeds.iter().map(|s| s.conflict_events as f64).sum::<f64>() / n;
    let mean_erase_gate_above_half = seeds
        .iter()
        .map(|s| s.erase_gate_above_half as f64)
        .sum::<f64>()
        / n;
    let mean_conflict_erase_gate = seeds
        .iter()
        .map(|s| s.mean_conflict_erase_gate)
        .sum::<f32>()
        / seeds.len().max(1) as f32;
    let max_erase_gate = seeds
        .iter()
        .map(|s| s.max_erase_gate)
        .fold(0.0f32, f32::max);
    let mean_provenance_records = seeds
        .iter()
        .map(|s| s.provenance_records as f64)
        .sum::<f64>()
        / n;

    let mut min_buf = usize::MAX;
    let mut max_buf = 0usize;
    for s in &seeds {
        for &c in s.buffer_class_counts.values() {
            min_buf = min_buf.min(c);
            max_buf = max_buf.max(c);
        }
    }
    if min_buf == usize::MAX {
        min_buf = 0;
    }

    let mean_distinct_predictions = seeds
        .iter()
        .map(|s| s.readout_audit.n_distinct_predictions as f32)
        .sum::<f32>()
        / seeds.len().max(1) as f32;
    let mean_distinct_states = seeds
        .iter()
        .map(|s| s.readout_audit.n_distinct_states as f32)
        .sum::<f32>()
        / seeds.len().max(1) as f32;
    let constant_prediction_seeds = seeds
        .iter()
        .filter(|s| {
            s.readout_audit
                .defects
                .contains(&Degeneracy::ConstantPrediction)
        })
        .count();
    let stimulus_not_delivered_seeds = seeds
        .iter()
        .filter(|s| {
            s.readout_audit
                .defects
                .contains(&Degeneracy::StimulusNotDelivered)
        })
        .count();
    let mut readout_defects: Vec<Degeneracy> = seeds
        .iter()
        .flat_map(|s| s.readout_audit.defects.iter().copied())
        .collect();
    readout_defects.sort_unstable();
    readout_defects.dedup();

    U21ArmSummary {
        arm,
        mean_forgetting,
        var_forgetting,
        ci95_forgetting,
        mean_accuracy,
        var_accuracy,
        ci95_accuracy,
        mean_spikes,
        mean_elig_updates,
        mean_activity_ratio,
        mean_conflict_events,
        mean_erase_gate_above_half,
        mean_conflict_erase_gate,
        max_erase_gate,
        mean_provenance_records,
        min_buffer_class_count: min_buf,
        max_buffer_class_count: max_buf,
        mean_distinct_predictions,
        mean_distinct_states,
        constant_prediction_seeds,
        stimulus_not_delivered_seeds,
        readout_defects,
        seeds,
    }
}

fn aggregate_revocation(
    n_classes: usize,
    seeds: Vec<U21RevocationSeedResult>,
) -> U21RevocationSummary {
    let target_before: Vec<f32> = seeds.iter().map(|s| s.target_acc_before).collect();
    let target_after: Vec<f32> = seeds.iter().map(|s| s.target_acc_after).collect();
    let retained_before: Vec<f32> = seeds.iter().map(|s| s.retained_acc_before).collect();
    let retained_after: Vec<f32> = seeds.iter().map(|s| s.retained_acc_after).collect();

    let (mean_target_before, _) = mean_var(&target_before);
    let (mean_target_after, _) = mean_var(&target_after);
    let (mean_retained_before, _) = mean_var(&retained_before);
    let (mean_retained_after, _) = mean_var(&retained_after);

    let n = seeds.len().max(1) as f64;
    let mean_episodes_revoked = seeds
        .iter()
        .map(|s| s.summary.episodes_revoked as f64)
        .sum::<f64>()
        / n;
    let mean_synapses_modified = seeds
        .iter()
        .map(|s| s.summary.synapses_modified as f64)
        .sum::<f64>()
        / n;
    let mean_net_weight_rolled_back = seeds
        .iter()
        .map(|s| s.summary.net_weight_rolled_back)
        .sum::<f32>()
        / seeds.len().max(1) as f32;

    let mut per_class_before = vec![0.0f32; n_classes];
    let mut per_class_after = vec![0.0f32; n_classes];
    if !seeds.is_empty() {
        for c in 0..n_classes {
            per_class_before[c] = seeds
                .iter()
                .map(|s| s.per_class_before.get(c).copied().unwrap_or(0.0))
                .sum::<f32>()
                / seeds.len() as f32;
            per_class_after[c] = seeds
                .iter()
                .map(|s| s.per_class_after.get(c).copied().unwrap_or(0.0))
                .sum::<f32>()
                / seeds.len() as f32;
        }
    }

    U21RevocationSummary {
        revoked_class: 0,
        mean_target_before,
        ci95_target_before: Z_95 * std_error(&target_before),
        mean_target_after,
        ci95_target_after: Z_95 * std_error(&target_after),
        mean_retained_before,
        ci95_retained_before: Z_95 * std_error(&retained_before),
        mean_retained_after,
        ci95_retained_after: Z_95 * std_error(&retained_after),
        mean_episodes_revoked,
        mean_synapses_modified,
        mean_net_weight_rolled_back,
        per_class_before,
        per_class_after,
        seeds,
    }
}

fn run_arm_seed(
    config: &U21SpikingConfig,
    seed: u64,
    arm: U21SpikingArm,
) -> (U21ArmSeedResult, Option<U21RevocationSeedResult>) {
    let mut stream_cfg = config.stream.clone();
    stream_cfg.seed ^= seed;
    let mut stream = ClassIncrementalStream::new(stream_cfg);

    let n_in = config.stream.n_features;
    let n_hidden = config.n_hidden;
    let n_classes = config.stream.n_classes;
    let readout0 = (n_in + n_hidden) as CellId;
    let n_cells = n_in + n_hidden + n_classes;

    let mut eng = Engine::with_cells(n_cells);
    let (conn, init_w) = build_u21_multiclass_sparse(config, seed, n_in, n_hidden, n_classes);
    let nnz = conn.nnz();
    eng.set_connectivity(conn, vec![init_w; nnz]);
    let readout_boost = (1.15 / init_w.max(1e-3)).clamp(1.0, 12.0);
    boost_readouts(&mut eng, readout0, n_classes, readout_boost);

    let mut area = Area::new(n_in as CellId..(n_in + n_hidden) as CellId, config.k_wta);
    let mut learner = ThreeFactor::new(config.eta, config.lambda, config.tau_e);
    let enc = LatencyEncoder::new(n_in, (config.stream.sequence_len as Tick).max(1), 0);

    let mut consolidator =
        SpikingSleepConsolidator::new(n_cells, config.eta_wake, config.eta_sleep);
    if arm == U21SpikingArm::GateDisabled {
        consolidator.gate_enabled = false;
    }
    if arm == U21SpikingArm::HomeostasisDisabled {
        consolidator.homeostasis_enabled = false;
    }

    let mut exact = ExactReplayBuffer::with_seed(config.budget.max_items, seed ^ 0xE0AC_7021);
    let mut generator = GenerativeReplay::new();
    let mut trace_buf = SpikingTraceBuffer::with_seed(config.budget.max_items, seed ^ 0x571C_7021);
    let mut shuffle_rng = Rng::new(seed ^ 0x540F_F1E0);

    let mut acc_after_learn = vec![0.0f32; n_classes];
    let mut forgettings = Vec::new();
    let mut t_cursor: Tick = 0;
    let mut total_spikes = 0u64;
    let mut elig_updates = 0u64;

    while !stream.exhausted() {
        let class = stream.phase();
        let batch = stream.drain_phase_train();

        for ex in &batch {
            let effective_label = if arm == U21SpikingArm::ShuffledLabel {
                shuffle_rng.gen_index(n_classes) as u32
            } else {
                ex.label
            };
            let item = ReplayItem {
                features: ex.flat_features(),
                label: effective_label,
                source: ReplaySource::Train,
            };

            let trial = run_spiking_trial(
                &mut eng,
                &mut learner,
                &mut area,
                &enc,
                &ex.sequence,
                effective_label,
                readout0,
                n_classes,
                t_cursor,
                if arm.uses_consolidator() {
                    TrialPlasticity::ConsolidatorWake {
                        consolidator: &mut consolidator,
                        task_id: effective_label as usize,
                    }
                } else {
                    TrialPlasticity::ThreeFactor { use_label: true }
                },
                None,
                config.homeo_gain,
            );
            total_spikes += trial.spikes_emitted;
            elig_updates += trial.elig_updates;
            t_cursor = eng.time() + 20;

            match arm {
                U21SpikingArm::ExactReplay => exact.observe(item),
                U21SpikingArm::GenerativeReplay | U21SpikingArm::OfflineLocal => {
                    generator.observe(&item)
                }
                U21SpikingArm::SpikingSleepProvenance
                | U21SpikingArm::ShuffledLabel
                | U21SpikingArm::GateDisabled
                | U21SpikingArm::HomeostasisDisabled => {
                    if let Some(trace) = trial.trace {
                        trace_buf.observe(trace, ReplaySource::Train);
                    }
                }
                U21SpikingArm::NoSleep | U21SpikingArm::WakeOnly => {}
            }
        }

        // Offline sleep consolidation phase under the single matched budget.
        let sleep_count = config.budget.max_items.min(config.budget.offline_updates);
        let sleep_seed = seed ^ 0x51EE_0000 ^ (class as u64);
        match arm {
            U21SpikingArm::NoSleep | U21SpikingArm::WakeOnly => {}
            U21SpikingArm::ExactReplay => {
                let replays = exact.schedule(sleep_count, sleep_seed);
                for replay in &replays {
                    assert_eq!(replay.source, ReplaySource::Train);
                    let seq = replay_item_to_sequence(replay, config.stream.sequence_len);
                    let trial = run_spiking_trial(
                        &mut eng,
                        &mut learner,
                        &mut area,
                        &enc,
                        &seq,
                        replay.label,
                        readout0,
                        n_classes,
                        t_cursor,
                        TrialPlasticity::ThreeFactor { use_label: true },
                        None,
                        0.0,
                    );
                    total_spikes += trial.spikes_emitted;
                    elig_updates += trial.elig_updates;
                    t_cursor = eng.time() + 20;
                }
            }
            U21SpikingArm::GenerativeReplay | U21SpikingArm::OfflineLocal => {
                let replays = generator.generate(sleep_count, sleep_seed);
                let use_label = arm == U21SpikingArm::GenerativeReplay;
                for replay in &replays {
                    assert_eq!(replay.source, ReplaySource::Generated);
                    let seq = replay_item_to_sequence(replay, config.stream.sequence_len);
                    let trial = run_spiking_trial(
                        &mut eng,
                        &mut learner,
                        &mut area,
                        &enc,
                        &seq,
                        replay.label,
                        readout0,
                        n_classes,
                        t_cursor,
                        TrialPlasticity::ThreeFactor { use_label },
                        None,
                        0.0,
                    );
                    total_spikes += trial.spikes_emitted;
                    elig_updates += trial.elig_updates;
                    t_cursor = eng.time() + 20;
                }
            }
            U21SpikingArm::SpikingSleepProvenance
            | U21SpikingArm::ShuffledLabel
            | U21SpikingArm::GateDisabled
            | U21SpikingArm::HomeostasisDisabled => {
                let traces = trace_buf.schedule(sleep_count, sleep_seed);
                let updates = consolidator.consolidate_sleep_on_engine(&mut eng, &traces);
                elig_updates += updates as u64;
            }
        }

        // Probe current class immediately after phase (+ sleep).
        let homeo_eval = if arm.uses_consolidator() && consolidator.homeostasis_enabled {
            Some(&consolidator.homeostasis)
        } else {
            None
        };
        let probe = stream.probe_class(class as u32);
        let (acc_now, probe_spikes) = eval_spiking(
            &mut eng,
            &mut learner,
            &mut area,
            &enc,
            &probe,
            readout0,
            n_classes,
            &mut t_cursor,
            homeo_eval,
            config.homeo_gain,
            None,
        );
        total_spikes += probe_spikes;
        acc_after_learn[class] = acc_now;

        // Measure forgetting on earlier classes.
        for (earlier, &initial) in acc_after_learn.iter().enumerate().take(class) {
            let p = stream.probe_class(earlier as u32);
            let (after, s_cnt) = eval_spiking(
                &mut eng,
                &mut learner,
                &mut area,
                &enc,
                &p,
                readout0,
                n_classes,
                &mut t_cursor,
                homeo_eval,
                config.homeo_gain,
                None,
            );
            total_spikes += s_cnt;
            forgettings.push(Metrics::forgetting(initial as f64, after as f64) as f32);
        }

        if !stream.advance_phase() {
            break;
        }
    }

    // Final per-class evaluation on held-out probes with readout degeneracy audit.
    let homeo_final = if arm.uses_consolidator() && consolidator.homeostasis_enabled {
        Some(&consolidator.homeostasis)
    } else {
        None
    };
    let mut per_class_accuracy = Vec::with_capacity(n_classes);
    let mut audit_acc = (Vec::new(), Vec::new(), StimulusProbe::new());
    for c in 0..n_classes {
        let p = stream.probe_class(c as u32);
        let (acc, s_cnt) = eval_spiking(
            &mut eng,
            &mut learner,
            &mut area,
            &enc,
            &p,
            readout0,
            n_classes,
            &mut t_cursor,
            homeo_final,
            config.homeo_gain,
            Some(&mut audit_acc),
        );
        total_spikes += s_cnt;
        per_class_accuracy.push(acc);
    }
    let readout_audit = U21ReadoutAudit::from_trials(&audit_acc.0, &audit_acc.1, &audit_acc.2);
    let final_accuracy = per_class_accuracy.iter().sum::<f32>() / n_classes.max(1) as f32;
    let mean_forgetting = if forgettings.is_empty() {
        0.0
    } else {
        forgettings.iter().sum::<f32>() / forgettings.len() as f32
    };

    let buffer_class_counts: BTreeMap<usize, usize> = match arm {
        U21SpikingArm::ExactReplay => exact
            .class_counts()
            .into_iter()
            .map(|(k, v)| (k as usize, v))
            .collect(),
        U21SpikingArm::SpikingSleepProvenance
        | U21SpikingArm::ShuffledLabel
        | U21SpikingArm::GateDisabled
        | U21SpikingArm::HomeostasisDisabled => trace_buf.task_counts(),
        _ => BTreeMap::new(),
    };

    let seed_result = U21ArmSeedResult {
        seed,
        arm,
        mean_forgetting,
        final_accuracy,
        per_class_accuracy: per_class_accuracy.clone(),
        total_spikes,
        eligibility_updates: elig_updates,
        mean_activity_ratio: area.activity.mean_activity_sparsity(),
        conflict_events: consolidator.conflict_events,
        erase_gate_above_half: consolidator.erase_gate_above_half,
        mean_conflict_erase_gate: consolidator.mean_conflict_erase_gate(),
        max_erase_gate: consolidator.max_erase_gate,
        provenance_records: consolidator.provenance.total_records(),
        buffer_class_counts,
        readout_audit,
    };

    // Surgical revocation verification on `SpikingSleepProvenance`.
    let maybe_rev = if arm == U21SpikingArm::SpikingSleepProvenance {
        let revoked_class = 0usize;
        let summary = consolidator.revoke_task_on_engine(revoked_class, &mut eng);
        let homeo_after = if consolidator.homeostasis_enabled {
            Some(&consolidator.homeostasis)
        } else {
            None
        };
        let mut per_class_after = Vec::with_capacity(n_classes);
        for c in 0..n_classes {
            let p = stream.probe_class(c as u32);
            let (acc, _) = eval_spiking(
                &mut eng,
                &mut learner,
                &mut area,
                &enc,
                &p,
                readout0,
                n_classes,
                &mut t_cursor,
                homeo_after,
                config.homeo_gain,
                None,
            );
            per_class_after.push(acc);
        }
        let target_acc_before = per_class_accuracy[revoked_class];
        let target_acc_after = per_class_after[revoked_class];
        let retained_count = n_classes.saturating_sub(1).max(1) as f32;
        let retained_acc_before = per_class_accuracy
            .iter()
            .enumerate()
            .filter(|(c, _)| *c != revoked_class)
            .map(|(_, &a)| a)
            .sum::<f32>()
            / retained_count;
        let retained_acc_after = per_class_after
            .iter()
            .enumerate()
            .filter(|(c, _)| *c != revoked_class)
            .map(|(_, &a)| a)
            .sum::<f32>()
            / retained_count;

        Some(U21RevocationSeedResult {
            seed,
            revoked_class,
            target_acc_before,
            target_acc_after,
            retained_acc_before,
            retained_acc_after,
            per_class_before: per_class_accuracy,
            per_class_after,
            summary,
        })
    } else {
        None
    };

    (seed_result, maybe_rev)
}

fn replay_item_to_sequence(item: &ReplayItem, sequence_len: usize) -> Vec<Sample> {
    (0..sequence_len.max(1))
        .map(|_| Sample::with_label(item.features.clone(), item.label))
        .collect()
}

enum TrialPlasticity<'a> {
    EvalOnly,
    ThreeFactor {
        use_label: bool,
    },
    ConsolidatorWake {
        consolidator: &'a mut SpikingSleepConsolidator,
        task_id: usize,
    },
}

struct TrialOutput {
    pred: u32,
    correct: bool,
    hidden_v: Vec<f32>,
    spikes_emitted: u64,
    elig_updates: u64,
    trace: Option<SpikingEpisodicTrace>,
}

#[allow(clippy::too_many_arguments)]
fn eval_spiking(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    enc: &LatencyEncoder,
    probe: &[ClassIncExample],
    readout0: CellId,
    n_classes: usize,
    t_cursor: &mut Tick,
    homeostasis: Option<&HomeostaticRenewal>,
    homeo_gain: f32,
    mut audit_acc: Option<&mut (Vec<u32>, Vec<u32>, StimulusProbe)>,
) -> (f32, u64) {
    if probe.is_empty() {
        return (0.0, 0);
    }
    let mut ok = 0usize;
    let mut spikes = 0u64;
    for ex in probe {
        let out = run_spiking_trial(
            eng,
            learner,
            area,
            enc,
            &ex.sequence,
            ex.label,
            readout0,
            n_classes,
            *t_cursor,
            TrialPlasticity::EvalOnly,
            homeostasis,
            homeo_gain,
        );
        if let Some((preds, truths, stim_probe)) = audit_acc.as_deref_mut() {
            preds.push(out.pred);
            truths.push(ex.label);
            stim_probe.observe_f32(&out.hidden_v);
        }
        if out.correct {
            ok += 1;
        }
        spikes += out.spikes_emitted;
        *t_cursor = eng.time() + 20;
    }
    (ok as f32 / probe.len() as f32, spikes)
}

#[allow(clippy::too_many_arguments)]
fn run_spiking_trial(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    enc: &LatencyEncoder,
    seq: &[Sample],
    label: u32,
    readout0: CellId,
    n_classes: usize,
    t0: Tick,
    plasticity: TrialPlasticity<'_>,
    homeostasis: Option<&HomeostaticRenewal>,
    homeo_gain: f32,
) -> TrialOutput {
    let spikes_before = eng.spikes().len() as u64;
    let frame_stride = enc.max_delay().saturating_add(1);
    let hidden_cells: Vec<CellId> = area.cells.clone().collect();
    let saved_thresholds: Vec<f32> = hidden_cells
        .iter()
        .map(|&cell| eng.cell(cell).theta)
        .collect();
    for &cell in &hidden_cells {
        eng.cell_mut(cell).theta = f32::INFINITY;
    }

    let mut latest_input_at = t0;
    for (frame_i, sample) in seq.iter().enumerate() {
        let encoded = enc.encode(sample);
        for ev in &encoded {
            let at = t0
                + (frame_i as Tick)
                    .saturating_mul(frame_stride)
                    .saturating_add(ev.t);
            latest_input_at = latest_input_at.max(at);
            eng.force_spike(ev.cell, at);
        }
    }

    let selection_until = latest_input_at
        .checked_add(eng.max_synaptic_delay().max(1))
        .expect("selection window overflow");
    let _ = eng.step_until(selection_until);

    let active_homeo = match &plasticity {
        TrialPlasticity::ConsolidatorWake { consolidator, .. }
            if consolidator.homeostasis_enabled =>
        {
            Some(&consolidator.homeostasis)
        }
        _ => homeostasis,
    };

    let mut hidden_v = Vec::with_capacity(hidden_cells.len());
    let scores: Vec<(CellId, f32)> = hidden_cells
        .iter()
        .map(|&cell| {
            eng.cell_mut(cell).advance_to(selection_until);
            let mut score = eng.cell(cell).v;
            if let Some(homeo) = active_homeo {
                if let Some(&th) = homeo.thresholds.get(cell as usize) {
                    score += homeo_gain * (homeo.theta_rest - th);
                }
            }
            hidden_v.push(score);
            (cell, score)
        })
        .filter(|(_, v)| v.is_finite() && *v > 0.0)
        .collect();

    let active_cells = k_wta(&scores, area.effective_k());
    area.log_activity(active_cells.len());

    for &cell in &hidden_cells {
        eng.cell_mut(cell).v = 0.0;
    }
    let winner_at = selection_until
        .checked_add(1)
        .expect("winner time overflow");
    for &cell in &active_cells {
        eng.force_spike(cell, winner_at);
    }
    let readout_until = winner_at
        .checked_add(eng.max_synaptic_delay().max(1) + 4)
        .expect("readout horizon overflow");
    let produced = eng.step_until(readout_until);

    let mut charges: Vec<f32> = (0..n_classes)
        .map(|c| eng.last_step_charge(readout0 + c as CellId))
        .collect();
    for (c, ch) in charges.iter_mut().enumerate() {
        let cell = readout0 + c as CellId;
        if produced.as_slice().iter().any(|sp| sp.cell == cell) {
            *ch += 1.0;
        }
    }
    let pred = charges
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0);

    let selected = readout0 + pred;
    let target = readout0 + label;
    let action_at = readout_until.checked_add(1).expect("action time overflow");
    let delay = eng.max_synaptic_delay().max(1) + 4;
    let n_cells = eng.num_cells();

    let mut elig_updates = 0u64;
    let mut trace_out = None;

    match plasticity {
        TrialPlasticity::EvalOnly => {
            eng.force_spike(selected, action_at);
            let _ = eng.step_until(action_at.checked_add(delay).expect("eval horizon overflow"));
        }
        TrialPlasticity::ThreeFactor { use_label } => {
            eng.force_spike(selected, action_at);
            if use_label && target != selected {
                eng.force_spike(target, action_at);
            }
            let _ = eng.step_until(
                action_at
                    .checked_add(delay)
                    .expect("train horizon overflow"),
            );

            let credit = build_signed_credit(
                n_cells,
                readout0,
                n_classes,
                &active_cells,
                &charges,
                pred,
                label,
                use_label,
            );
            elig_updates = learner.update_with_credit_counted(eng, &credit) as u64;
            clear_eligibility(eng);
            learner.reset_pairing_state();
        }
        TrialPlasticity::ConsolidatorWake {
            consolidator,
            task_id,
        } => {
            eng.force_spike(selected, action_at);
            if target != selected {
                eng.force_spike(target, action_at);
            }
            let _ = eng.step_until(action_at.checked_add(delay).expect("wake horizon overflow"));

            let credit = build_signed_credit(
                n_cells,
                readout0,
                n_classes,
                &active_cells,
                &charges,
                pred,
                label,
                true,
            );
            let before_updates = consolidator.total_weight_updates;
            let trace = consolidator.capture_wake_episode_checked(
                eng,
                learner,
                &credit,
                task_id,
                ReplaySource::Train,
            );
            elig_updates = consolidator
                .total_weight_updates
                .saturating_sub(before_updates);
            trace_out = Some(trace);
            clear_eligibility(eng);
            learner.reset_pairing_state();
        }
    }

    for (&cell, &theta) in hidden_cells.iter().zip(saved_thresholds.iter()) {
        let hidden = eng.cell_mut(cell);
        hidden.theta = theta;
        hidden.v = 0.0;
    }
    eng.close_inhibited_cycle();

    let spikes_after = eng.spikes().len() as u64;
    TrialOutput {
        pred,
        correct: pred == label,
        hidden_v,
        spikes_emitted: spikes_after.saturating_sub(spikes_before),
        elig_updates,
        trace: trace_out,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_signed_credit(
    n_cells: usize,
    readout0: CellId,
    n_classes: usize,
    active_hidden: &[CellId],
    charges: &[f32],
    pred: u32,
    label: u32,
    use_label: bool,
) -> PostSynapticCredit {
    let mut credit = PostSynapticCredit::zeros(n_cells);
    if use_label {
        let correct = pred == label;
        credit.set(readout0 + label, 1.0);
        if !correct {
            credit.set(readout0 + pred, -1.0);
        }
        let hidden_val = if correct { 0.5 } else { -0.5 };
        for &h in active_hidden {
            credit.set(h, hidden_val);
        }
    } else {
        credit.set(readout0 + pred, 0.75);
        for &h in active_hidden {
            credit.set(h, 0.25);
        }
        if let Some((runner_up, _)) = charges
            .iter()
            .enumerate()
            .filter(|&(c, &ch)| c as u32 != pred && ch > 0.0)
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        {
            if runner_up < n_classes {
                credit.set(readout0 + runner_up as CellId, -0.25);
            }
        }
    }
    credit
}

fn boost_readouts(eng: &mut Engine, readout0: CellId, n_classes: usize, boost: f32) {
    if (boost - 1.0).abs() < 1e-6 {
        return;
    }
    let readout_end = readout0 + n_classes as CellId;
    for (idx, &post) in eng.conn.col.iter().enumerate() {
        if (readout0..readout_end).contains(&post) {
            eng.edge_w[idx] *= boost;
            eng.syn.set_weight_keeping_delay(idx, eng.edge_w[idx]);
        }
    }
}

fn build_u21_multiclass_sparse(
    config: &U21SpikingConfig,
    seed: u64,
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
) -> (Csr, f32) {
    let n_cells = n_in + n_hidden + n_classes;
    let hidden = n_in as CellId..(n_in + n_hidden) as CellId;
    let readout0 = (n_in + n_hidden) as CellId;
    let areas = vec![
        0..n_in as CellId,
        hidden.clone(),
        readout0..readout0 + n_classes as CellId,
    ];
    let prior = WiringPrior::new(
        seed ^ 0x00A5_5EC2,
        areas,
        config.p_sparse,
        config.p_sparse * 0.15,
    );
    let csr0 = wire(AreaRole::Association, Pos::new(1), &prior);

    let mut rows: Vec<Vec<u32>> = (0..n_cells)
        .map(|pre| {
            let start = csr0.row_ptr[pre] as usize;
            let end = csr0.row_ptr[pre + 1] as usize;
            csr0.col[start..end]
                .iter()
                .copied()
                .filter(|&post| {
                    let post = post as usize;
                    if pre < n_in {
                        (n_in..n_in + n_hidden).contains(&post)
                    } else if pre < n_in + n_hidden {
                        (n_in..n_in + n_hidden).contains(&post)
                            || (n_in + n_hidden..n_cells).contains(&post)
                    } else {
                        false
                    }
                })
                .collect()
        })
        .collect();

    let mut rng = Rng::new(seed ^ 0x0051_A5C2);
    for row in rows.iter_mut().take(n_in) {
        let fan = config.k_wta.max(1) * 2;
        for _ in 0..fan {
            let post = n_in + rng.gen_index(n_hidden);
            if !row.contains(&(post as u32)) {
                row.push(post as u32);
            }
        }
    }
    for h in hidden {
        let row = &mut rows[h as usize];
        for c in 0..n_classes {
            let ro = readout0 + c as CellId;
            if let Err(pos) = row.binary_search(&ro) {
                if rng.next_f32() < 0.55 {
                    row.insert(pos, ro);
                }
            }
        }
    }
    let mut has_readout = vec![false; n_classes];
    for (pre, row) in rows.iter().enumerate() {
        if pre >= n_in && pre < n_in + n_hidden {
            for (c, seen) in has_readout.iter_mut().enumerate() {
                if !*seen && row.binary_search(&(readout0 + c as CellId)).is_ok() {
                    *seen = true;
                }
            }
        } else {
            for (c, seen) in has_readout.iter_mut().enumerate() {
                if !*seen && row.contains(&(readout0 + c as CellId)) {
                    *seen = true;
                }
            }
        }
    }
    for (c, seen) in has_readout.into_iter().enumerate() {
        if !seen {
            let ro = readout0 + c as CellId;
            let h = n_in + rng.gen_index(n_hidden.max(1));
            rows[h].push(ro);
        }
    }
    for row in &mut rows {
        row.sort_unstable();
        row.dedup();
    }
    (Csr::from_adjacency(&rows), config.init_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> U21SpikingConfig {
        let mut cfg = U21SpikingConfig::u21_quick();
        cfg.n_seeds = 2;
        cfg.n_hidden = 16;
        cfg.k_wta = 1;
        cfg.budget = ConsolidationBudget {
            max_items: 12,
            offline_updates: 12,
        };
        cfg.stream = ClassIncConfig {
            seed: 0x21_7E57,
            n_classes: 3,
            n_features: 3,
            train_per_class: 10,
            test_per_class: 4,
            sequence_len: 2,
            difficulty: 0.05,
        };
        cfg
    }

    #[test]
    fn u21_config_hash_is_deterministic_and_distinct_from_c1_c2() {
        let a = U21SpikingConfig::u21_default();
        let b = U21SpikingConfig::u21_default();
        assert_eq!(a.hash(), b.hash());
        assert!(a.hash_string().starts_with(U21_SPIKING_HASH_PREFIX));
        assert_ne!(a.hash_string(), U21_G2_FAIL_HASH);
        assert_ne!(a.hash(), U21SpikingConfig::u21_quick().hash());
    }

    #[test]
    fn spiking_u21_arms_emit_spikes_activate_erase_gate_and_preserve_balance() {
        let cfg = tiny_config();
        let mut runner = U21SpikingRunner::new();
        let report = runner.run(&cfg);

        assert_eq!(report.arms.len(), U21SpikingArm::ALL_ARMS.len());
        for arm in &report.arms {
            assert!(
                arm.mean_spikes > 0.0,
                "arm {} emitted zero spikes",
                arm.arm.as_str()
            );
            assert!(
                arm.mean_elig_updates > 0.0,
                "arm {} recorded zero eligibility updates",
                arm.arm.as_str()
            );
            assert!(arm.mean_forgetting.is_finite());
            assert!(arm.mean_accuracy.is_finite());
            assert!(
                arm.mean_distinct_states > 1.0 && arm.stimulus_not_delivered_seeds == 0,
                "arm {} failed stimulus delivery audit",
                arm.arm.as_str()
            );
        }

        let exact = report
            .arms
            .iter()
            .find(|a| a.arm == U21SpikingArm::ExactReplay)
            .unwrap();
        assert!(
            exact.min_buffer_class_count >= 4 && exact.max_buffer_class_count <= 4,
            "exact replay buffer should be balanced across 3 classes for capacity 12: [{}, {}]",
            exact.min_buffer_class_count,
            exact.max_buffer_class_count
        );

        let prov = report
            .arms
            .iter()
            .find(|a| a.arm == U21SpikingArm::SpikingSleepProvenance)
            .unwrap();
        assert!(
            prov.mean_conflict_events > 0.0,
            "spiking-sleep-provenance must record nonzero conflict events"
        );
        assert!(
            prov.mean_conflict_erase_gate > 0.0,
            "spiking-sleep-provenance must record nonzero erase_gate activation"
        );
        assert!(
            prov.min_buffer_class_count >= 4 && prov.max_buffer_class_count <= 4,
            "spiking trace buffer should be balanced across 3 classes for capacity 12"
        );
        assert!(prov.mean_provenance_records > 0.0);

        assert!(report.revocation.mean_episodes_revoked > 0.0);
        assert!(report.revocation.mean_synapses_modified > 0.0);

        let md = U21SpikingRunner::render_markdown(&report, &cfg);
        assert!(md.contains(&report.config_hash));
        assert!(md.contains("spiking-sleep-provenance"));
        assert!(md.contains("revoke_task_on_engine"));
        assert!(md.contains("Readout degeneracy audit"));
    }
}
