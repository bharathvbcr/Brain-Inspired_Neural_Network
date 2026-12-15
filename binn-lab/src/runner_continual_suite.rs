//! Unified multi-seed continual learning suite (Split-SHD & Synthetic).
//!
//! Evaluates the local spiking path (`Engine` + `Area` k-WTA + `ThreeFactor`)
//! against parameter-matched pure-Rust hidden-layer gradient baselines:
//! - Diagonal Fisher EWC (`ContinualEwcBaseline`)
//! - Online Synaptic Intelligence (`ContinualSiBaseline`)
//! - Algorithm R Reservoir Experience Replay (`ContinualErBaseline::new_er`)
//! - Algorithm R Dark Experience Replay++ (`ContinualErBaseline::new_derpp`)
//!
//! Opt-in only: requires `kill_gate_override` (`--enable-c2` / `--override-g2-for c2`
//! / `BINN_OVERRIDE_G2_FOR=c2`). Does not reopen Gate G2 FAIL under `c1-118207fbc3eaba53`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use binn_areas::{k_wta, wire, Area, AreaRole, Pos, WiringPrior};
use binn_core::{Csr, Rng, Tick};
use binn_data::{
    default_shd_dir, load_fixture, load_shd_split, ClassIncConfig, ClassIncrementalStream,
    ContinualStream, Encoder, LatencyEncoder, Metrics, Sample, ShdSplit, SplitShdConfig,
    SplitShdExample, SplitShdStream,
};
use binn_engine::{CellId, Engine};
use binn_learn::{
    match_mlp_hidden_width, ContinualErBaseline, ContinualEwcBaseline, ContinualSiBaseline,
    Modulators, ThreeFactor, CONTINUAL_DERPP_BASELINE_LABEL, CONTINUAL_ER_BASELINE_LABEL,
    CONTINUAL_EWC_BASELINE_LABEL, CONTINUAL_SI_BASELINE_LABEL, DEFAULT_PARAM_MATCH_TOLERANCE,
};

use crate::guards::{Degeneracy, CONSTANT_PREDICTOR_EPS, MIN_EVAL_SAMPLES};
use crate::runner::clear_eligibility;

/// Protocol version mixed into every continual-suite config hash.
pub const CONTINUAL_SUITE_PROTOCOL_VERSION: u64 = 1;

/// Hash prefix for continual-suite runs (distinct from `c1-` and `c2-`).
pub const CONTINUAL_SUITE_HASH_PREFIX: &str = "cs-";

/// Dataset selection for the unified continual suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinualDataset {
    /// Split-SHD: 20 spoken-digit classes in 5 sequential 4-class phases.
    SplitShd,
    /// Legacy synthetic prototype stream (`ClassIncrementalStream`).
    Synthetic,
}

impl ContinualDataset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SplitShd => "split-shd",
            Self::Synthetic => "synthetic",
        }
    }
}

/// Preregistered gate verdict for the continual learning suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinualGateVerdict {
    /// Quick / CI fixture / under-seeded run — never a scientific PASS/FAIL.
    Pilot,
    /// Cleared all preregistered BINN bars (parameter parity, GC7 sparsity,
    /// accuracy floor, and forgetting bar vs matched baselines).
    Pass,
    /// Missed one or more preregistered bars.
    Fail,
}

impl ContinualGateVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
        }
    }
}

/// Configuration for [`ContinualSuiteRunner`].
#[derive(Clone, Debug, PartialEq)]
pub struct ContinualSuiteConfig {
    /// Dataset stream (`SplitShd` or `Synthetic`).
    pub dataset: ContinualDataset,
    /// Optional path to full `BINNSHD1` cache directory (ignored if `use_fixture` is true).
    pub shd_dir: Option<PathBuf>,
    /// Use the repo CI fixture instead of full SHD cache.
    pub use_fixture: bool,
    /// Master seed; per-seed schedule derives deterministically via golden-ratio XOR.
    pub master_seed: u64,
    /// Number of seeds to execute.
    pub n_seeds: usize,
    /// Minimum seeds required for a scientific (non-PILOT) verdict.
    pub scientific_n_seeds: usize,
    /// Quick / CI preset flag.
    pub quick: bool,
    /// Hidden population size for the local spiking network.
    pub n_hidden_local: usize,
    /// k-WTA cap for the local spiking network.
    pub k_wta: usize,
    /// Sparse connectivity probability for the local spiking network.
    pub p_sparse: f32,
    /// Initial synaptic weight for the local spiking network.
    pub init_w: f32,
    /// Three-factor plasticity learning rate `eta`.
    pub eta: f32,
    /// Three-factor weight decay `lambda`.
    pub lambda: f32,
    /// Eligibility trace time constant `tau_e`.
    pub tau_e: f32,
    /// Learning rate for parameter-matched gradient baselines.
    pub baseline_lr: f32,
    /// Diagonal Fisher EWC penalty `lambda_ewc`.
    pub lambda_ewc: f32,
    /// Synaptic Intelligence quadratic penalty `c_si`.
    pub c_si: f32,
    /// Synaptic Intelligence damping constant `xi`.
    pub si_xi: f32,
    /// DER++ logit distillation weight `alpha`.
    pub derpp_alpha: f32,
    /// DER++ label replay cross-entropy weight `beta`.
    pub derpp_beta: f32,
    /// Disclosed Algorithm R reservoir buffer capacity for ER and DER++.
    pub replay_capacity: usize,
    /// Maximum allowed relative parameter discrepancy (`0.05` = 5%).
    pub param_match_tolerance: f64,
    /// Explicit kill-gate override (`--enable-c2` / `--override-g2-for c2`).
    pub kill_gate_override: bool,
}

impl ContinualSuiteConfig {
    /// Scientific Split-SHD schedule (10 seeds, full `BINNSHD1` cache).
    pub fn scientific_split_shd() -> Self {
        Self {
            dataset: ContinualDataset::SplitShd,
            shd_dir: None,
            use_fixture: false,
            master_seed: 0xC25D_2026_1214_0001,
            n_seeds: 10,
            scientific_n_seeds: 10,
            quick: false,
            n_hidden_local: 128,
            k_wta: 4,
            p_sparse: 0.15,
            init_w: 0.12,
            eta: 0.25,
            lambda: 0.002,
            tau_e: 40.0,
            baseline_lr: 0.05,
            lambda_ewc: 15.0,
            c_si: 1.0,
            si_xi: 0.1,
            derpp_alpha: 0.5,
            derpp_beta: 0.5,
            replay_capacity: 200,
            param_match_tolerance: DEFAULT_PARAM_MATCH_TOLERANCE,
            kill_gate_override: false,
        }
    }

    /// Fast CI / smoke Split-SHD preset backed by the repo `BINNSHD1` fixture.
    pub fn quick_split_shd() -> Self {
        let mut c = Self::scientific_split_shd();
        c.use_fixture = true;
        c.quick = true;
        c.n_seeds = 2;
        c.n_hidden_local = 64;
        c.k_wta = 2;
        c.p_sparse = 0.35;
        c.replay_capacity = 32;
        c
    }

    /// Synthetic class-incremental preset (replaces ad-hoc `continual_learning.rs`).
    pub fn quick_synthetic() -> Self {
        let mut c = Self::quick_split_shd();
        c.dataset = ContinualDataset::Synthetic;
        c.n_seeds = 3;
        c.n_hidden_local = 48;
        c.k_wta = 2;
        c.p_sparse = 0.35;
        c.baseline_lr = 0.10;
        c.replay_capacity = 32;
        c
    }

    /// Deterministic seed schedule of length `n_seeds`.
    pub fn seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|i| self.master_seed ^ GOLDEN.wrapping_mul(i as u64 + 1))
            .collect()
    }

    /// Stable FNV-1a 64-bit config hash (`kill_gate_override` excluded).
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, CONTINUAL_SUITE_PROTOCOL_VERSION);
        mix(&mut h, self.dataset as u64);
        mix(&mut h, u64::from(self.use_fixture));
        mix(&mut h, self.master_seed);
        mix(&mut h, self.n_seeds as u64);
        mix(&mut h, self.scientific_n_seeds as u64);
        mix(&mut h, u64::from(self.quick));
        mix(&mut h, self.n_hidden_local as u64);
        mix(&mut h, self.k_wta as u64);
        mix(&mut h, self.p_sparse.to_bits() as u64);
        mix(&mut h, self.init_w.to_bits() as u64);
        mix(&mut h, self.eta.to_bits() as u64);
        mix(&mut h, self.lambda.to_bits() as u64);
        mix(&mut h, self.tau_e.to_bits() as u64);
        mix(&mut h, self.baseline_lr.to_bits() as u64);
        mix(&mut h, self.lambda_ewc.to_bits() as u64);
        mix(&mut h, self.c_si.to_bits() as u64);
        mix(&mut h, self.si_xi.to_bits() as u64);
        mix(&mut h, self.derpp_alpha.to_bits() as u64);
        mix(&mut h, self.derpp_beta.to_bits() as u64);
        mix(&mut h, self.replay_capacity as u64);
        mix(&mut h, self.param_match_tolerance.to_bits());
        h
    }

    /// Hex config hash string (`cs-...`).
    pub fn hash_string(&self) -> String {
        format!("{}{:016x}", CONTINUAL_SUITE_HASH_PREFIX, self.hash())
    }
}

/// Metrics for one continual learning arm on one seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinualArmMetrics {
    pub n_params: usize,
    /// Final mean accuracy `A_T` across all evaluated classes.
    pub final_accuracy: f32,
    /// Mean relative forgetting `F_T` via [`Metrics::forgetting`].
    pub forgetting: f32,
    /// Activity sparsity (`Metrics::sparsity`) for spiking learners; `0.0` for dense MLPs.
    pub activity_sparsity: f32,
    /// Number of distinct predicted classes on the final evaluation probe.
    pub n_distinct_predictions: usize,
    /// Whether the final evaluation readout triggered a fatal [`Degeneracy`].
    pub degenerate: bool,
}

/// Per-seed results across all 5 continual learning arms.
#[derive(Clone, Debug, PartialEq)]
pub struct ContinualSuiteSeedResult {
    pub seed: u64,
    pub n_params_local: usize,
    pub n_params_baseline: usize,
    pub baseline_hidden: usize,
    pub param_rel_error: f64,
    pub local: ContinualArmMetrics,
    pub ewc: ContinualArmMetrics,
    pub si: ContinualArmMetrics,
    pub er: ContinualArmMetrics,
    pub derpp: ContinualArmMetrics,
}

/// Aggregated summary for one arm across seeds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinualArmSummary {
    pub mean_n_params: usize,
    pub mean_accuracy: f32,
    pub mean_forgetting: f32,
    pub mean_activity_sparsity: f32,
    pub any_degenerate: bool,
}

/// Complete multi-seed report from [`ContinualSuiteRunner`].
#[derive(Clone, Debug)]
pub struct ContinualSuiteReport {
    pub config_hash: String,
    pub protocol_version: u64,
    pub dataset: ContinualDataset,
    pub is_fixture: bool,
    pub n_classes: usize,
    pub n_phases: usize,
    pub n_features: usize,
    pub replay_policy: &'static str,
    pub replay_capacity: usize,
    pub param_match_tolerance: f64,
    pub max_param_rel_error: f64,
    pub param_parity_ok: bool,
    pub sparsity_ok: bool,
    pub local_readout_ok: bool,
    pub local_beats_reg_forgetting: bool,
    pub verdict: ContinualGateVerdict,
    pub local: ContinualArmSummary,
    pub ewc: ContinualArmSummary,
    pub si: ContinualArmSummary,
    pub er: ContinualArmSummary,
    pub derpp: ContinualArmSummary,
    pub seeds: Vec<ContinualSuiteSeedResult>,
}

/// Unified continual learning suite runner.
#[derive(Default)]
pub struct ContinualSuiteRunner;

impl ContinualSuiteRunner {
    pub fn new() -> Self {
        Self
    }

    /// Execute the full multi-seed suite.
    ///
    /// Panics if `config.kill_gate_override` is false.
    pub fn run(&mut self, config: &ContinualSuiteConfig) -> Result<ContinualSuiteReport, String> {
        assert!(
            config.kill_gate_override,
            "ContinualSuiteRunner::run requires kill_gate_override (CLI --enable-c2)"
        );

        let shd_split = match config.dataset {
            ContinualDataset::SplitShd => {
                let split = if config.use_fixture {
                    load_fixture()?
                } else {
                    let dir = config.shd_dir.clone().unwrap_or_else(default_shd_dir);
                    load_shd_split(&dir)?
                };
                Some(split)
            }
            ContinualDataset::Synthetic => None,
        };

        let mut seeds = Vec::with_capacity(config.n_seeds);
        let (n_classes, n_phases, n_features, is_fixture) = match (&config.dataset, &shd_split) {
            (ContinualDataset::SplitShd, Some(split)) => {
                for seed in config.seeds() {
                    seeds.push(run_split_shd_seed(config, split, seed));
                }
                (split.n_classes, 5usize, split.n_in, split.fixture)
            }
            (ContinualDataset::Synthetic, _) => {
                let base_cfg = if config.quick {
                    ClassIncConfig::quick(config.master_seed)
                } else {
                    ClassIncConfig::scientific(config.master_seed)
                };
                for seed in config.seeds() {
                    seeds.push(run_synthetic_seed(config, &base_cfg, seed));
                }
                (
                    base_cfg.n_classes,
                    base_cfg.n_classes,
                    base_cfg.n_features,
                    true,
                )
            }
            _ => unreachable!(),
        };

        let local = summarize_arm(seeds.iter().map(|s| s.local));
        let ewc = summarize_arm(seeds.iter().map(|s| s.ewc));
        let si = summarize_arm(seeds.iter().map(|s| s.si));
        let er = summarize_arm(seeds.iter().map(|s| s.er));
        let derpp = summarize_arm(seeds.iter().map(|s| s.derpp));

        let max_param_rel_error = seeds
            .iter()
            .map(|s| s.param_rel_error)
            .fold(0.0f64, f64::max);
        let param_parity_ok = max_param_rel_error <= config.param_match_tolerance + 1e-12;
        let sparsity_ok =
            local.mean_activity_sparsity > 0.0 && local.mean_activity_sparsity <= 0.15;
        let local_readout_ok = !local.any_degenerate;
        let reg_min_forgetting = ewc.mean_forgetting.min(si.mean_forgetting);
        let local_beats_reg_forgetting = local.mean_forgetting + 1e-6 < reg_min_forgetting;

        let verdict = if config.quick || is_fixture || config.n_seeds < config.scientific_n_seeds {
            ContinualGateVerdict::Pilot
        } else if param_parity_ok
            && sparsity_ok
            && local_readout_ok
            && local_beats_reg_forgetting
            && local.mean_accuracy > (1.0 / n_classes.max(1) as f32) + 0.05
        {
            ContinualGateVerdict::Pass
        } else {
            ContinualGateVerdict::Fail
        };

        Ok(ContinualSuiteReport {
            config_hash: config.hash_string(),
            protocol_version: CONTINUAL_SUITE_PROTOCOL_VERSION,
            dataset: config.dataset,
            is_fixture,
            n_classes,
            n_phases,
            n_features,
            replay_policy: "reservoir-algorithm-r",
            replay_capacity: config.replay_capacity,
            param_match_tolerance: config.param_match_tolerance,
            max_param_rel_error,
            param_parity_ok,
            sparsity_ok,
            local_readout_ok,
            local_beats_reg_forgetting,
            verdict,
            local,
            ewc,
            si,
            er,
            derpp,
            seeds,
        })
    }

    /// Render deterministic markdown report (bit-identical across repeated runs with same seed).
    pub fn render_results_markdown(
        report: &ContinualSuiteReport,
        config: &ContinualSuiteConfig,
    ) -> String {
        let mut md = String::new();
        md.push_str(
            "# Unified Continual Learning Suite — Split-SHD & Matched Gradient Baselines\n\n",
        );
        md.push_str(
            "**Kill-gate override:** exploratory post-G2 continual branch. \
             Gate G2 FAIL under `c1-118207fbc3eaba53` still stands; running this suite \
             requires `--enable-c2` / `--override-g2-for c2`.\n\n",
        );
        md.push_str(&format!("- config hash: `{}`\n", report.config_hash));
        md.push_str(&format!(
            "- protocol version: {}\n",
            report.protocol_version
        ));
        md.push_str(&format!(
            "- dataset: `{}` (fixture={}, phases={}, classes={}, features={})\n",
            report.dataset.as_str(),
            report.is_fixture,
            report.n_phases,
            report.n_classes,
            report.n_features
        ));
        md.push_str(&format!(
            "- seeds: {} (quick/PILOT={})\n",
            report.seeds.len(),
            config.quick
        ));
        md.push_str(&format!(
            "- replay policy: `{}` (replay_capacity={})\n",
            report.replay_policy, report.replay_capacity
        ));
        md.push_str(&format!(
            "- parameter parity: n_params_local={}, n_params_baseline={}, max_rel_err={:.2}% (tolerance={:.2}%, ok={})\n",
            report.local.mean_n_params,
            report.ewc.mean_n_params,
            report.max_param_rel_error * 100.0,
            report.param_match_tolerance * 100.0,
            report.param_parity_ok
        ));
        md.push_str(&format!(
            "- baselines: `{}`, `{}`, `{}`, `{}`\n",
            CONTINUAL_EWC_BASELINE_LABEL,
            CONTINUAL_SI_BASELINE_LABEL,
            CONTINUAL_ER_BASELINE_LABEL,
            CONTINUAL_DERPP_BASELINE_LABEL
        ));
        md.push_str(&format!(
            "- gate verdict: **{}**\n\n",
            report.verdict.as_str()
        ));

        md.push_str("## Summary\n\n");
        md.push_str(
            "| arm | n_params_local | n_params_baseline | activity_sparsity | A_T | F_T |\n",
        );
        md.push_str("|---|---:|---:|---:|---:|---:|\n");
        let n_loc = report.local.mean_n_params;
        md.push_str(&format!(
            "| local-binn | {} | - | {:.4} | {:.4} | {:.4} |\n",
            n_loc,
            report.local.mean_activity_sparsity,
            report.local.mean_accuracy,
            report.local.mean_forgetting
        ));
        for (name, arm) in [
            ("ewc", report.ewc),
            ("si", report.si),
            ("er", report.er),
            ("derpp", report.derpp),
        ] {
            md.push_str(&format!(
                "| {} | {} | {} | {:.4} | {:.4} | {:.4} |\n",
                name,
                n_loc,
                arm.mean_n_params,
                arm.mean_activity_sparsity,
                arm.mean_accuracy,
                arm.mean_forgetting
            ));
        }
        md.push('\n');

        md.push_str("## Per-seed\n\n");
        md.push_str(
            "| seed | n_params_local | n_params_baseline | activity_sparsity | A_T_local | F_T_local | A_T_ewc | F_T_ewc | A_T_si | F_T_si | A_T_er | F_T_er | A_T_derpp | F_T_derpp |\n",
        );
        md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for s in &report.seeds {
            md.push_str(&format!(
                "| {} | {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
                s.seed,
                s.n_params_local,
                s.n_params_baseline,
                s.local.activity_sparsity,
                s.local.final_accuracy,
                s.local.forgetting,
                s.ewc.final_accuracy,
                s.ewc.forgetting,
                s.si.final_accuracy,
                s.si.forgetting,
                s.er.final_accuracy,
                s.er.forgetting,
                s.derpp.final_accuracy,
                s.derpp.forgetting,
            ));
        }
        md.push('\n');
        md.push_str("## Preregistered gate checks\n\n");
        md.push_str(&format!(
            "- parameter parity within {:.1}%: {}\n",
            report.param_match_tolerance * 100.0,
            report.param_parity_ok
        ));
        md.push_str(&format!(
            "- GC7 activity_sparsity in (0, 0.15]: {} (measured={:.4})\n",
            report.sparsity_ok, report.local.mean_activity_sparsity
        ));
        md.push_str(&format!(
            "- local readout non-degenerate: {}\n",
            report.local_readout_ok
        ));
        md.push_str(&format!(
            "- local F_T below min(EWC, SI): {}\n",
            report.local_beats_reg_forgetting
        ));
        md.push_str(
            "- preregistration protocol: `results/PREREG_2026-12-14_CONTINUAL_LEARNING_SUITE.md`\n",
        );
        md
    }
}

fn summarize_arm(iter: impl Iterator<Item = ContinualArmMetrics>) -> ContinualArmSummary {
    let v: Vec<ContinualArmMetrics> = iter.collect();
    let n = v.len().max(1);
    ContinualArmSummary {
        mean_n_params: v.iter().map(|x| x.n_params).sum::<usize>() / n,
        mean_accuracy: v.iter().map(|x| x.final_accuracy).sum::<f32>() / n as f32,
        mean_forgetting: v.iter().map(|x| x.forgetting).sum::<f32>() / n as f32,
        mean_activity_sparsity: v.iter().map(|x| x.activity_sparsity).sum::<f32>() / n as f32,
        any_degenerate: v.iter().any(|x| x.degenerate),
    }
}

/// Audit multi-class predictions against ground truth for readout [`Degeneracy`].
fn audit_multiclass_readout(preds: &[u32], truths: &[u32]) -> (usize, Vec<Degeneracy>) {
    assert_eq!(preds.len(), truths.len());
    let n = preds.len();
    let distinct_preds: BTreeSet<u32> = preds.iter().copied().collect();
    let mut class_counts: BTreeMap<u32, usize> = BTreeMap::new();
    let mut n_correct = 0usize;
    for (&p, &t) in preds.iter().zip(truths.iter()) {
        *class_counts.entry(t).or_insert(0) += 1;
        if p == t {
            n_correct += 1;
        }
    }

    let mut defects = Vec::new();
    if n < MIN_EVAL_SAMPLES {
        defects.push(Degeneracy::UnderpoweredEvalSet);
    }
    if n > 0 && class_counts.len() <= 1 {
        defects.push(Degeneracy::SingleClassEvalSet);
    }
    if n > 0 && distinct_preds.len() <= 1 {
        defects.push(Degeneracy::ConstantPrediction);
    }
    if n > 0 {
        let accuracy = n_correct as f32 / n as f32;
        let max_count = class_counts.values().copied().max().unwrap_or(0);
        let majority_rate = max_count as f32 / n as f32;
        if (accuracy - majority_rate).abs() <= CONSTANT_PREDICTOR_EPS {
            defects.push(Degeneracy::EqualsMajorityClass);
        }
    }
    defects.sort_unstable();
    defects.dedup();
    (distinct_preds.len(), defects)
}

fn has_fatal_degeneracy(defects: &[Degeneracy]) -> bool {
    defects.iter().any(|d| d.is_fatal())
}

fn mean_f32(iter: impl Iterator<Item = f32>) -> f32 {
    let v: Vec<f32> = iter.collect();
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f32>() / v.len() as f32
    }
}

fn run_split_shd_seed(
    config: &ContinualSuiteConfig,
    split: &ShdSplit,
    seed: u64,
) -> ContinualSuiteSeedResult {
    let stream_cfg = if config.quick {
        SplitShdConfig::quick(seed)
    } else {
        SplitShdConfig::scientific(seed)
    };
    let mut stream = SplitShdStream::from_split(split, stream_cfg.clone());
    let local = run_local_split_shd(config, &mut stream, seed);

    let cap = match_mlp_hidden_width(local.n_params, split.n_in, stream.n_classes());
    let (ewc, si, er, derpp) =
        run_matched_baselines_on_split_shd(config, split, &stream_cfg, cap.n_hidden, seed);

    ContinualSuiteSeedResult {
        seed,
        n_params_local: local.n_params,
        n_params_baseline: cap.matched_params,
        baseline_hidden: cap.n_hidden,
        param_rel_error: cap.relative_error,
        local,
        ewc,
        si,
        er,
        derpp,
    }
}

fn run_synthetic_seed(
    config: &ContinualSuiteConfig,
    base_cfg: &ClassIncConfig,
    seed: u64,
) -> ContinualSuiteSeedResult {
    let mut stream_cfg = base_cfg.clone();
    stream_cfg.seed ^= seed;
    let mut stream = ClassIncrementalStream::new(stream_cfg.clone());
    let local = run_local_synthetic(config, &mut stream, seed);

    let cap = match_mlp_hidden_width(local.n_params, stream_cfg.n_features, stream_cfg.n_classes);
    let (ewc, si, er, derpp) =
        run_matched_baselines_on_synthetic(config, &stream_cfg, cap.n_hidden, seed);

    ContinualSuiteSeedResult {
        seed,
        n_params_local: local.n_params,
        n_params_baseline: cap.matched_params,
        baseline_hidden: cap.n_hidden,
        param_rel_error: cap.relative_error,
        local,
        ewc,
        si,
        er,
        derpp,
    }
}

fn run_matched_baselines_on_split_shd(
    config: &ContinualSuiteConfig,
    split: &ShdSplit,
    stream_cfg: &SplitShdConfig,
    n_hidden: usize,
    seed: u64,
) -> (
    ContinualArmMetrics,
    ContinualArmMetrics,
    ContinualArmMetrics,
    ContinualArmMetrics,
) {
    let n_in = split.n_in;
    let n_classes = stream_cfg.n_phases * stream_cfg.classes_per_phase;

    let mut ewc = ContinualEwcBaseline::new(
        n_in,
        n_hidden,
        n_classes,
        config.baseline_lr,
        config.lambda_ewc,
        seed,
    );
    let mut si = ContinualSiBaseline::new(
        n_in,
        n_hidden,
        n_classes,
        config.baseline_lr,
        config.c_si,
        config.si_xi,
        seed,
    );
    let mut er = ContinualErBaseline::new_er(
        n_in,
        n_hidden,
        n_classes,
        config.baseline_lr,
        config.replay_capacity,
        seed,
    );
    let mut derpp = ContinualErBaseline::new_derpp(
        n_in,
        n_hidden,
        n_classes,
        config.baseline_lr,
        config.derpp_alpha,
        config.derpp_beta,
        config.replay_capacity,
        seed,
    );

    let mut stream = SplitShdStream::from_split(split, stream_cfg.clone());
    let n_phases = stream.n_phases();

    let mut ewc_init = vec![None; n_phases];
    let mut si_init = vec![None; n_phases];
    let mut er_init = vec![None; n_phases];
    let mut derpp_init = vec![None; n_phases];
    let mut ewc_forg = Vec::new();
    let mut si_forg = Vec::new();
    let mut er_forg = Vec::new();
    let mut derpp_forg = Vec::new();

    while !stream.exhausted() {
        let p = stream.phase();
        let batch = stream.drain_phase_train();
        let flat_batch: Vec<(Vec<f32>, u32)> = batch
            .iter()
            .map(|ex| (ex.flat_features(), ex.label))
            .collect();

        for (feat, label) in &flat_batch {
            ewc.observe(feat, *label);
            si.observe(feat, *label);
            er.observe(feat, *label);
            derpp.observe(feat, *label);
        }
        ewc.consolidate_task(&flat_batch);
        si.consolidate_task();

        let probe = to_flat_shd(&stream.probe_phase(p));
        if !probe.is_empty() {
            ewc_init[p] = Some(ewc.accuracy(&probe));
            si_init[p] = Some(si.accuracy(&probe));
            er_init[p] = Some(er.accuracy(&probe));
            derpp_init[p] = Some(derpp.accuracy(&probe));
        }

        for prev in 0..p {
            let prev_probe = to_flat_shd(&stream.probe_phase(prev));
            if prev_probe.is_empty() {
                continue;
            }
            if let Some(a0) = ewc_init[prev] {
                ewc_forg
                    .push(Metrics::forgetting(a0 as f64, ewc.accuracy(&prev_probe) as f64) as f32);
            }
            if let Some(a0) = si_init[prev] {
                si_forg
                    .push(Metrics::forgetting(a0 as f64, si.accuracy(&prev_probe) as f64) as f32);
            }
            if let Some(a0) = er_init[prev] {
                er_forg
                    .push(Metrics::forgetting(a0 as f64, er.accuracy(&prev_probe) as f64) as f32);
            }
            if let Some(a0) = derpp_init[prev] {
                derpp_forg.push(
                    Metrics::forgetting(a0 as f64, derpp.accuracy(&prev_probe) as f64) as f32,
                );
            }
        }

        if !stream.advance_phase() {
            break;
        }
    }

    let mut all_probes = Vec::new();
    for p in 0..n_phases {
        all_probes.extend(to_flat_shd(&stream.probe_phase(p)));
    }
    let truths: Vec<u32> = all_probes.iter().map(|(_, y)| *y).collect();
    let ewc_preds: Vec<u32> = all_probes.iter().map(|(x, _)| ewc.predict(x)).collect();
    let si_preds: Vec<u32> = all_probes.iter().map(|(x, _)| si.predict(x)).collect();
    let er_preds: Vec<u32> = all_probes.iter().map(|(x, _)| er.predict(x)).collect();
    let derpp_preds: Vec<u32> = all_probes.iter().map(|(x, _)| derpp.predict(x)).collect();
    let (ewc_distinct, ewc_defects) = audit_multiclass_readout(&ewc_preds, &truths);
    let (si_distinct, si_defects) = audit_multiclass_readout(&si_preds, &truths);
    let (er_distinct, er_defects) = audit_multiclass_readout(&er_preds, &truths);
    let (derpp_distinct, derpp_defects) = audit_multiclass_readout(&derpp_preds, &truths);

    (
        ContinualArmMetrics {
            n_params: ewc.n_params(),
            final_accuracy: ewc.accuracy(&all_probes),
            forgetting: mean_f32(ewc_forg.into_iter()),
            activity_sparsity: 0.0,
            n_distinct_predictions: ewc_distinct,
            degenerate: has_fatal_degeneracy(&ewc_defects),
        },
        ContinualArmMetrics {
            n_params: si.n_params(),
            final_accuracy: si.accuracy(&all_probes),
            forgetting: mean_f32(si_forg.into_iter()),
            activity_sparsity: 0.0,
            n_distinct_predictions: si_distinct,
            degenerate: has_fatal_degeneracy(&si_defects),
        },
        ContinualArmMetrics {
            n_params: er.n_params(),
            final_accuracy: er.accuracy(&all_probes),
            forgetting: mean_f32(er_forg.into_iter()),
            activity_sparsity: 0.0,
            n_distinct_predictions: er_distinct,
            degenerate: has_fatal_degeneracy(&er_defects),
        },
        ContinualArmMetrics {
            n_params: derpp.n_params(),
            final_accuracy: derpp.accuracy(&all_probes),
            forgetting: mean_f32(derpp_forg.into_iter()),
            activity_sparsity: 0.0,
            n_distinct_predictions: derpp_distinct,
            degenerate: has_fatal_degeneracy(&derpp_defects),
        },
    )
}

fn run_matched_baselines_on_synthetic(
    config: &ContinualSuiteConfig,
    stream_cfg: &ClassIncConfig,
    n_hidden: usize,
    seed: u64,
) -> (
    ContinualArmMetrics,
    ContinualArmMetrics,
    ContinualArmMetrics,
    ContinualArmMetrics,
) {
    let n_in = stream_cfg.n_features;
    let n_classes = stream_cfg.n_classes;

    let mut ewc = ContinualEwcBaseline::new(
        n_in,
        n_hidden,
        n_classes,
        config.baseline_lr,
        config.lambda_ewc,
        seed,
    );
    let mut si = ContinualSiBaseline::new(
        n_in,
        n_hidden,
        n_classes,
        config.baseline_lr,
        config.c_si,
        config.si_xi,
        seed,
    );
    let mut er = ContinualErBaseline::new_er(
        n_in,
        n_hidden,
        n_classes,
        config.baseline_lr,
        config.replay_capacity,
        seed,
    );
    let mut derpp = ContinualErBaseline::new_derpp(
        n_in,
        n_hidden,
        n_classes,
        config.baseline_lr,
        config.derpp_alpha,
        config.derpp_beta,
        config.replay_capacity,
        seed,
    );

    let mut stream = ClassIncrementalStream::new(stream_cfg.clone());
    let n_phases = stream.n_phases();

    let mut ewc_init = vec![0.0f32; n_phases];
    let mut si_init = vec![0.0f32; n_phases];
    let mut er_init = vec![0.0f32; n_phases];
    let mut derpp_init = vec![0.0f32; n_phases];
    let mut ewc_forg = Vec::new();
    let mut si_forg = Vec::new();
    let mut er_forg = Vec::new();
    let mut derpp_forg = Vec::new();

    while !stream.exhausted() {
        let p = stream.phase();
        let batch = stream.drain_phase_train();
        let flat_batch: Vec<(Vec<f32>, u32)> = batch
            .iter()
            .map(|ex| (ex.flat_features(), ex.label))
            .collect();

        for (feat, label) in &flat_batch {
            ewc.observe(feat, *label);
            si.observe(feat, *label);
            er.observe(feat, *label);
            derpp.observe(feat, *label);
        }
        ewc.consolidate_task(&flat_batch);
        si.consolidate_task();

        let probe: Vec<_> = stream
            .probe_phase(p)
            .into_iter()
            .map(|e| (e.flat_features(), e.label))
            .collect();
        ewc_init[p] = ewc.accuracy(&probe);
        si_init[p] = si.accuracy(&probe);
        er_init[p] = er.accuracy(&probe);
        derpp_init[p] = derpp.accuracy(&probe);

        for prev in 0..p {
            let prev_probe: Vec<_> = stream
                .probe_phase(prev)
                .into_iter()
                .map(|e| (e.flat_features(), e.label))
                .collect();
            ewc_forg.push(Metrics::forgetting(
                ewc_init[prev] as f64,
                ewc.accuracy(&prev_probe) as f64,
            ) as f32);
            si_forg.push(
                Metrics::forgetting(si_init[prev] as f64, si.accuracy(&prev_probe) as f64) as f32,
            );
            er_forg.push(
                Metrics::forgetting(er_init[prev] as f64, er.accuracy(&prev_probe) as f64) as f32,
            );
            derpp_forg.push(Metrics::forgetting(
                derpp_init[prev] as f64,
                derpp.accuracy(&prev_probe) as f64,
            ) as f32);
        }

        if !stream.advance_phase() {
            break;
        }
    }

    let mut all_probes = Vec::new();
    for p in 0..n_phases {
        all_probes.extend(
            stream
                .probe_phase(p)
                .into_iter()
                .map(|e| (e.flat_features(), e.label)),
        );
    }
    let truths: Vec<u32> = all_probes.iter().map(|(_, y)| *y).collect();
    let ewc_preds: Vec<u32> = all_probes.iter().map(|(x, _)| ewc.predict(x)).collect();
    let si_preds: Vec<u32> = all_probes.iter().map(|(x, _)| si.predict(x)).collect();
    let er_preds: Vec<u32> = all_probes.iter().map(|(x, _)| er.predict(x)).collect();
    let derpp_preds: Vec<u32> = all_probes.iter().map(|(x, _)| derpp.predict(x)).collect();
    let (ewc_distinct, ewc_defects) = audit_multiclass_readout(&ewc_preds, &truths);
    let (si_distinct, si_defects) = audit_multiclass_readout(&si_preds, &truths);
    let (er_distinct, er_defects) = audit_multiclass_readout(&er_preds, &truths);
    let (derpp_distinct, derpp_defects) = audit_multiclass_readout(&derpp_preds, &truths);

    (
        ContinualArmMetrics {
            n_params: ewc.n_params(),
            final_accuracy: ewc.accuracy(&all_probes),
            forgetting: mean_f32(ewc_forg.into_iter()),
            activity_sparsity: 0.0,
            n_distinct_predictions: ewc_distinct,
            degenerate: has_fatal_degeneracy(&ewc_defects),
        },
        ContinualArmMetrics {
            n_params: si.n_params(),
            final_accuracy: si.accuracy(&all_probes),
            forgetting: mean_f32(si_forg.into_iter()),
            activity_sparsity: 0.0,
            n_distinct_predictions: si_distinct,
            degenerate: has_fatal_degeneracy(&si_defects),
        },
        ContinualArmMetrics {
            n_params: er.n_params(),
            final_accuracy: er.accuracy(&all_probes),
            forgetting: mean_f32(er_forg.into_iter()),
            activity_sparsity: 0.0,
            n_distinct_predictions: er_distinct,
            degenerate: has_fatal_degeneracy(&er_defects),
        },
        ContinualArmMetrics {
            n_params: derpp.n_params(),
            final_accuracy: derpp.accuracy(&all_probes),
            forgetting: mean_f32(derpp_forg.into_iter()),
            activity_sparsity: 0.0,
            n_distinct_predictions: derpp_distinct,
            degenerate: has_fatal_degeneracy(&derpp_defects),
        },
    )
}

fn to_flat_shd(examples: &[SplitShdExample]) -> Vec<(Vec<f32>, u32)> {
    examples
        .iter()
        .map(|ex| (ex.flat_features(), ex.label))
        .collect()
}

fn run_local_split_shd(
    config: &ContinualSuiteConfig,
    stream: &mut SplitShdStream,
    seed: u64,
) -> ContinualArmMetrics {
    let n_in = stream.n_features();
    let n_hidden = config.n_hidden_local;
    let n_classes = stream.n_classes();
    let readout0 = (n_in + n_hidden) as CellId;
    let n_cells = n_in + n_hidden + n_classes;

    let mut eng = Engine::with_cells(n_cells);
    let (conn, init_w) = build_sparse_topology(
        seed,
        n_in,
        n_hidden,
        n_classes,
        config.p_sparse,
        config.k_wta,
        config.init_w,
    );
    let nnz = conn.nnz();
    eng.set_connectivity(conn, vec![init_w; nnz]);
    let readout_boost = (1.15 / init_w.max(1e-3)).clamp(1.0, 12.0);
    boost_readouts(&mut eng, readout0, n_classes, readout_boost);

    let mut area = Area::new(n_in as CellId..(n_in + n_hidden) as CellId, config.k_wta);
    let mut learner = ThreeFactor::new(config.eta, config.lambda, config.tau_e);

    let n_phases = stream.n_phases();
    let mut acc_after_phase: Vec<Option<f32>> = vec![None; n_phases];
    let mut forgettings = Vec::new();
    let mut t_cursor: Tick = 0;

    while !stream.exhausted() {
        let p = stream.phase();
        let batch = stream.drain_phase_train();
        for ex in &batch {
            let _ = run_shd_spiking_trial(
                &mut eng,
                &mut learner,
                &mut area,
                ex,
                readout0,
                n_classes,
                t_cursor,
                true,
            );
            t_cursor = eng.time() + 20;
        }

        let probe = stream.probe_phase(p);
        if !probe.is_empty() {
            acc_after_phase[p] = Some(eval_local_shd(
                &mut eng,
                &mut learner,
                &mut area,
                &probe,
                readout0,
                n_classes,
                &mut t_cursor,
            ));
        }

        for (prev, initial_opt) in acc_after_phase.iter().enumerate().take(p) {
            let Some(initial) = *initial_opt else {
                continue;
            };
            let prev_probe = stream.probe_phase(prev);
            if prev_probe.is_empty() {
                continue;
            }
            let after = eval_local_shd(
                &mut eng,
                &mut learner,
                &mut area,
                &prev_probe,
                readout0,
                n_classes,
                &mut t_cursor,
            );
            forgettings.push(Metrics::forgetting(initial as f64, after as f64) as f32);
        }

        if !stream.advance_phase() {
            break;
        }
    }

    let mut all_probes = Vec::new();
    for p in 0..n_phases {
        all_probes.extend(stream.probe_phase(p));
    }
    let (final_accuracy, final_preds, final_truths) = eval_local_shd_audited(
        &mut eng,
        &mut learner,
        &mut area,
        &all_probes,
        readout0,
        n_classes,
        &mut t_cursor,
    );
    let (n_distinct_predictions, defects) = audit_multiclass_readout(&final_preds, &final_truths);

    let activity_sparsity = if area.activity.is_empty() {
        0.0
    } else {
        mean_f32(
            area.activity
                .samples()
                .iter()
                .map(|s| Metrics::sparsity(s.winners, s.n)),
        )
    };

    ContinualArmMetrics {
        n_params: nnz,
        final_accuracy,
        forgetting: mean_f32(forgettings.into_iter()),
        activity_sparsity,
        n_distinct_predictions,
        degenerate: has_fatal_degeneracy(&defects),
    }
}

fn run_local_synthetic(
    config: &ContinualSuiteConfig,
    stream: &mut ClassIncrementalStream,
    seed: u64,
) -> ContinualArmMetrics {
    let n_in = stream.n_features();
    let n_hidden = config.n_hidden_local;
    let n_classes = stream.n_classes();
    let readout0 = (n_in + n_hidden) as CellId;
    let n_cells = n_in + n_hidden + n_classes;

    let mut eng = Engine::with_cells(n_cells);
    let (conn, init_w) = build_sparse_topology(
        seed,
        n_in,
        n_hidden,
        n_classes,
        config.p_sparse,
        config.k_wta,
        config.init_w,
    );
    let nnz = conn.nnz();
    eng.set_connectivity(conn, vec![init_w; nnz]);
    let readout_boost = (1.15 / init_w.max(1e-3)).clamp(1.0, 12.0);
    boost_readouts(&mut eng, readout0, n_classes, readout_boost);

    let mut area = Area::new(n_in as CellId..(n_in + n_hidden) as CellId, config.k_wta);
    let mut learner = ThreeFactor::new(config.eta, config.lambda, config.tau_e);
    let enc = LatencyEncoder::new(n_in, (stream.config().sequence_len as Tick).max(1), 0);

    let n_phases = stream.n_phases();
    let mut acc_after_phase = vec![0.0f32; n_phases];
    let mut forgettings = Vec::new();
    let mut t_cursor: Tick = 0;

    while !stream.exhausted() {
        let p = stream.phase();
        let batch = stream.drain_phase_train();
        for ex in &batch {
            let _ = run_sample_spiking_trial(
                &mut eng,
                &mut learner,
                &mut area,
                &enc,
                &ex.sequence,
                ex.label,
                readout0,
                n_classes,
                t_cursor,
                true,
            );
            t_cursor = eng.time() + 20;
        }
        let probe = stream.probe_phase(p);
        let mut ok = 0usize;
        for ex in &probe {
            if run_sample_spiking_trial(
                &mut eng,
                &mut learner,
                &mut area,
                &enc,
                &ex.sequence,
                ex.label,
                readout0,
                n_classes,
                t_cursor,
                false,
            )
            .0
            {
                ok += 1;
            }
            t_cursor = eng.time() + 20;
        }
        acc_after_phase[p] = if probe.is_empty() {
            0.0
        } else {
            ok as f32 / probe.len() as f32
        };

        for (prev, &initial) in acc_after_phase.iter().enumerate().take(p) {
            let prev_probe = stream.probe_phase(prev);
            let mut ok_prev = 0usize;
            for ex in &prev_probe {
                if run_sample_spiking_trial(
                    &mut eng,
                    &mut learner,
                    &mut area,
                    &enc,
                    &ex.sequence,
                    ex.label,
                    readout0,
                    n_classes,
                    t_cursor,
                    false,
                )
                .0
                {
                    ok_prev += 1;
                }
                t_cursor = eng.time() + 20;
            }
            let after = if prev_probe.is_empty() {
                0.0
            } else {
                ok_prev as f32 / prev_probe.len() as f32
            };
            forgettings.push(Metrics::forgetting(initial as f64, after as f64) as f32);
        }

        if !stream.advance_phase() {
            break;
        }
    }

    let mut total_ok = 0usize;
    let mut total_n = 0usize;
    let mut final_preds = Vec::new();
    let mut final_truths = Vec::new();
    for p in 0..n_phases {
        let probe = stream.probe_phase(p);
        for ex in &probe {
            let (correct, pred) = run_sample_spiking_trial(
                &mut eng,
                &mut learner,
                &mut area,
                &enc,
                &ex.sequence,
                ex.label,
                readout0,
                n_classes,
                t_cursor,
                false,
            );
            if correct {
                total_ok += 1;
            }
            final_preds.push(pred);
            final_truths.push(ex.label);
            total_n += 1;
            t_cursor = eng.time() + 20;
        }
    }
    let final_accuracy = if total_n == 0 {
        0.0
    } else {
        total_ok as f32 / total_n as f32
    };
    let (n_distinct_predictions, defects) = audit_multiclass_readout(&final_preds, &final_truths);
    let activity_sparsity = if area.activity.is_empty() {
        0.0
    } else {
        mean_f32(
            area.activity
                .samples()
                .iter()
                .map(|s| Metrics::sparsity(s.winners, s.n)),
        )
    };

    ContinualArmMetrics {
        n_params: nnz,
        final_accuracy,
        forgetting: mean_f32(forgettings.into_iter()),
        activity_sparsity,
        n_distinct_predictions,
        degenerate: has_fatal_degeneracy(&defects),
    }
}

fn eval_local_shd(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    probe: &[SplitShdExample],
    readout0: CellId,
    n_classes: usize,
    t_cursor: &mut Tick,
) -> f32 {
    eval_local_shd_audited(eng, learner, area, probe, readout0, n_classes, t_cursor).0
}

fn eval_local_shd_audited(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    probe: &[SplitShdExample],
    readout0: CellId,
    n_classes: usize,
    t_cursor: &mut Tick,
) -> (f32, Vec<u32>, Vec<u32>) {
    if probe.is_empty() {
        return (0.0, Vec::new(), Vec::new());
    }
    let mut ok = 0usize;
    let mut preds = Vec::with_capacity(probe.len());
    let mut truths = Vec::with_capacity(probe.len());
    for ex in probe {
        let (correct, pred) = run_shd_spiking_trial(
            eng, learner, area, ex, readout0, n_classes, *t_cursor, false,
        );
        if correct {
            ok += 1;
        }
        preds.push(pred);
        truths.push(ex.label);
        *t_cursor = eng.time() + 20;
    }
    (ok as f32 / probe.len() as f32, preds, truths)
}

#[allow(clippy::too_many_arguments)]
fn run_shd_spiking_trial(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    ex: &SplitShdExample,
    readout0: CellId,
    n_classes: usize,
    t0: Tick,
    train: bool,
) -> (bool, u32) {
    let hidden_cells: Vec<CellId> = area.cells.clone().collect();
    let saved_thresholds: Vec<f32> = hidden_cells
        .iter()
        .map(|&cell| eng.cell(cell).theta)
        .collect();
    for &cell in &hidden_cells {
        eng.cell_mut(cell).theta = f32::INFINITY;
    }

    let mut latest_input_at = t0;
    for tt in 0..ex.t {
        let row = ex.frame(tt);
        let at = t0 + tt as Tick;
        for (c, &v) in row.iter().enumerate() {
            if v > 0.0 {
                eng.force_spike(c as CellId, at);
                latest_input_at = latest_input_at.max(at);
            }
        }
    }

    finish_spiking_trial(
        eng,
        learner,
        area,
        &hidden_cells,
        &saved_thresholds,
        latest_input_at,
        ex.label,
        readout0,
        n_classes,
        train,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_sample_spiking_trial(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    enc: &LatencyEncoder,
    seq: &[Sample],
    label: u32,
    readout0: CellId,
    n_classes: usize,
    t0: Tick,
    train: bool,
) -> (bool, u32) {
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

    finish_spiking_trial(
        eng,
        learner,
        area,
        &hidden_cells,
        &saved_thresholds,
        latest_input_at,
        label,
        readout0,
        n_classes,
        train,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_spiking_trial(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    hidden_cells: &[CellId],
    saved_thresholds: &[f32],
    latest_input_at: Tick,
    label: u32,
    readout0: CellId,
    n_classes: usize,
    train: bool,
) -> (bool, u32) {
    let selection_until = latest_input_at
        .checked_add(eng.max_synaptic_delay().max(1))
        .expect("selection window overflow");
    let _ = eng.step_until(selection_until);

    let scores: Vec<(CellId, f32)> = hidden_cells
        .iter()
        .map(|&cell| {
            eng.cell_mut(cell).advance_to(selection_until);
            (cell, eng.cell(cell).v)
        })
        .filter(|(_, v)| v.is_finite() && *v > 0.0)
        .collect();

    let active_cells = k_wta(&scores, area.effective_k());
    area.log_activity(active_cells.len());

    for &cell in hidden_cells {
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

    if train {
        let correct = pred == label;
        let reward = if correct { 1.0 } else { -1.0 };
        eng.force_spike(selected, action_at);
        let until_sel = action_at
            .checked_add(delay)
            .expect("selected horizon overflow");
        let _ = eng.step_until(until_sel);
        let _ = learner.update_counted(eng, Modulators::reward(reward));
        clear_eligibility(eng);
        if !correct && target != selected {
            let target_at = until_sel
                .checked_add(2)
                .expect("target action time overflow");
            eng.force_spike(target, target_at);
            let until_tgt = target_at
                .checked_add(delay)
                .expect("target horizon overflow");
            let _ = eng.step_until(until_tgt);
            let _ = learner.update_counted(eng, Modulators::reward(1.0));
            clear_eligibility(eng);
        }
    } else {
        eng.force_spike(selected, action_at);
        let until = action_at
            .checked_add(delay)
            .expect("trial horizon overflow");
        let _ = eng.step_until(until);
    }

    for (&cell, &theta) in hidden_cells.iter().zip(saved_thresholds.iter()) {
        let hidden = eng.cell_mut(cell);
        hidden.theta = theta;
        hidden.v = 0.0;
    }
    eng.close_inhibited_cycle();

    (pred == label, pred)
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

fn build_sparse_topology(
    seed: u64,
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    p_sparse: f32,
    k_wta: usize,
    init_w: f32,
) -> (Csr, f32) {
    let n_cells = n_in + n_hidden + n_classes;
    let hidden = n_in as CellId..(n_in + n_hidden) as CellId;
    let readout0 = (n_in + n_hidden) as CellId;
    let areas = vec![
        0..n_in as CellId,
        hidden.clone(),
        readout0..readout0 + n_classes as CellId,
    ];
    let prior = WiringPrior::new(seed ^ 0x00A5_5EC2, areas, p_sparse, p_sparse * 0.15);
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
        let fan = k_wta.max(1) * 2;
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
    (Csr::from_adjacency(&rows), init_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "kill_gate_override")]
    fn suite_refuses_without_kill_gate_override() {
        let cfg = ContinualSuiteConfig::quick_split_shd();
        let mut runner = ContinualSuiteRunner::new();
        let _ = runner.run(&cfg);
    }

    #[test]
    fn quick_split_shd_is_bit_deterministic_and_parameter_matched() {
        let mut cfg = ContinualSuiteConfig::quick_split_shd();
        cfg.kill_gate_override = true;
        cfg.n_seeds = 2;

        let mut r1 = ContinualSuiteRunner::new();
        let rep1 = r1.run(&cfg).unwrap();
        let md1 = ContinualSuiteRunner::render_results_markdown(&rep1, &cfg);

        let mut r2 = ContinualSuiteRunner::new();
        let rep2 = r2.run(&cfg).unwrap();
        let md2 = ContinualSuiteRunner::render_results_markdown(&rep2, &cfg);

        assert_eq!(
            md1, md2,
            "markdown output must be bit-identical across runs"
        );
        assert_eq!(rep1.verdict, ContinualGateVerdict::Pilot);
        assert!(
            rep1.param_parity_ok,
            "baseline params drifted by {:.2}% (> 5%)",
            rep1.max_param_rel_error * 100.0
        );
        for token in [
            "n_params_local",
            "n_params_baseline",
            "activity_sparsity",
            "A_T",
            "F_T",
            "local-binn",
            "ewc",
            "si",
            "er",
            "derpp",
            "reservoir-algorithm-r",
        ] {
            assert!(
                md1.contains(token),
                "markdown missing required token: {token}"
            );
        }
    }

    #[test]
    fn audit_multiclass_readout_catches_constant_predictor() {
        let preds = vec![0u32; 60];
        let truths: Vec<u32> = (0..60).map(|i| (i % 4) as u32).collect();
        let (distinct, defects) = audit_multiclass_readout(&preds, &truths);
        assert_eq!(distinct, 1);
        assert!(defects.contains(&Degeneracy::ConstantPrediction));
        assert!(has_fatal_degeneracy(&defects));
    }
}
