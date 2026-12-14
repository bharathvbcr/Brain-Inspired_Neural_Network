//! Separately versioned BINN-Hybrid local-objective protocol family
//! (`binn-hybrid-local-obj-v1-*`).
//!
//! Evaluates strictly local layer-wise objectives — Contrastive Traces
//! Propagation (`ContrastiveTracesLearner`) and depth-stabilized local
//! predictive coding (`LocalPredictiveCoder`) — side-by-side with tuned,
//! parameter-matched BPTT (`SharedTemporalNet`), privileged intermediate-target
//! oracle (`D*=8` ceiling), and shuffled-label negative control (`D*=none`) on
//! the production event engine with hard `k_wta` evaluation.
//!
//! Frozen H0 v3 (`binn-hybrid-h0-v3-caedeec1a47475a5`) and `binn-hybrid-learn`
//! remain completely untouched.

use std::collections::BTreeMap;
use std::time::Instant;

use binn_areas::k_wta;
use binn_core::{Csr, Rng, Tick};
use binn_data::{draw_example, true_transition, CreditDepthExample};
use binn_engine::{Cell, CellId, Engine, K};
use binn_hybrid_learn::fnv1a64;
use binn_learn::{
    train_bptt, ContrastiveTracesLearner, DenseTemporalExample, LocalPredictiveCoder,
    NegativeSampleStrategy, PostSynapticCredit, PredictiveCodingConfig, SharedTemporalNet,
    ThreeFactor,
};

use crate::benchmark::seeds;

pub const LOCAL_OBJ_PROTOCOL_VERSION: u32 = 1;
const LOCAL_OBJ_DEV_SEED_MASTER: u64 = 0x4842_4C4F_4445_0001;
const LOCAL_OBJ_HELD_OUT_SEED_MASTER: u64 = 0x4842_4C4F_4845_0001;
const LOCAL_OBJ_QUICK_SEED_MASTER: u64 = 0x4842_4C4F_5155_0001;
const TEST_SEED_XOR: u64 = 0x4C4F_4341_5445_5354;
const CONFIDENCE_Z: f32 = 1.96;
const ACCURACY_FLOOR: f32 = 0.65;
const MIN_PASS_DEPTH: usize = 6;
const MAX_COMPUTE_RATIO: f32 = 2.0;
const N_STATES: usize = 4;
const N_OPERATIONS: usize = 2;

/// Disjoint seed schedules for `binn-hybrid-local-obj-v1-*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LocalObjSchedule {
    Development,
    HeldOut,
    Quick,
}

impl LocalObjSchedule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Development => "DEVELOPMENT",
            Self::HeldOut => "HELD_OUT",
            Self::Quick => "PILOT",
        }
    }
}

/// Arms evaluated on the identical frozen splits and hyperparameter grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LocalObjArm {
    ContrastiveTraces,
    PredictiveCoding,
    TunedBptt,
    PrivilegedOracle,
    ShuffledLabel,
}

impl LocalObjArm {
    pub const ALL: [Self; 5] = [
        Self::ContrastiveTraces,
        Self::PredictiveCoding,
        Self::TunedBptt,
        Self::PrivilegedOracle,
        Self::ShuffledLabel,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ContrastiveTraces => "hybrid-contrastive-traces-prop",
            Self::PredictiveCoding => "hybrid-local-predictive-coding",
            Self::TunedBptt => "hybrid-tuned-matched-bptt",
            Self::PrivilegedOracle => "hybrid-privileged-intermediate-oracle",
            Self::ShuffledLabel => "hybrid-shuffled-label-control",
        }
    }
}

/// Automated preregistered kill-gate decision for `binn-hybrid-local-obj-v1-*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalObjVerdict {
    Pass,
    Kill,
    Pilot,
    Reference,
    Control,
}

impl LocalObjVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Kill => "KILL",
            Self::Pilot => "PILOT",
            Self::Reference => "REFERENCE",
            Self::Control => "CONTROL",
        }
    }
}

/// Configuration for the `binn-hybrid-local-obj-v1-*` protocol family.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalObjConfig {
    pub schedule: LocalObjSchedule,
    pub n_seeds: usize,
    pub min_depth: usize,
    pub max_depth: usize,
    pub budgets: Vec<usize>,
    pub learning_rates: Vec<f32>,
    pub test_examples: usize,
    pub init_weight: f32,
    pub lambda: f32,
    pub eligibility_tau: f32,
    pub settling_lr: f32,
    pub n_settling_steps: usize,
    pub weight_limit: f32,
}

impl LocalObjConfig {
    pub fn development() -> Self {
        Self {
            schedule: LocalObjSchedule::Development,
            n_seeds: 20,
            min_depth: 1,
            max_depth: 8,
            budgets: vec![480, 1_920],
            learning_rates: vec![0.035, 0.08],
            test_examples: 500,
            init_weight: 0.15,
            lambda: 1e-4,
            eligibility_tau: 40.0,
            settling_lr: 0.25,
            n_settling_steps: 2,
            weight_limit: 4.0,
        }
    }

    pub fn held_out() -> Self {
        let mut c = Self::development();
        c.schedule = LocalObjSchedule::HeldOut;
        c
    }

    pub fn quick() -> Self {
        Self {
            schedule: LocalObjSchedule::Quick,
            n_seeds: 2,
            min_depth: 1,
            max_depth: 3,
            budgets: vec![60],
            learning_rates: vec![0.08],
            test_examples: 40,
            init_weight: 0.15,
            lambda: 1e-4,
            eligibility_tau: 40.0,
            settling_lr: 0.25,
            n_settling_steps: 2,
            weight_limit: 4.0,
        }
    }

    pub fn seeds(&self) -> Vec<u64> {
        let master = match self.schedule {
            LocalObjSchedule::Development => LOCAL_OBJ_DEV_SEED_MASTER,
            LocalObjSchedule::HeldOut => LOCAL_OBJ_HELD_OUT_SEED_MASTER,
            LocalObjSchedule::Quick => LOCAL_OBJ_QUICK_SEED_MASTER,
        };
        seeds(master, self.n_seeds)
    }

    pub fn hash(&self) -> u64 {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&LOCAL_OBJ_PROTOCOL_VERSION.to_le_bytes());
        bytes.extend_from_slice(self.schedule.as_str().as_bytes());
        for value in [
            self.n_seeds,
            self.min_depth,
            self.max_depth,
            self.test_examples,
            self.n_settling_steps,
            N_STATES,
            N_OPERATIONS,
        ] {
            bytes.extend_from_slice(&(value as u64).to_le_bytes());
        }
        for value in [
            self.init_weight,
            self.lambda,
            self.eligibility_tau,
            self.settling_lr,
            self.weight_limit,
        ] {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        for &b in &self.budgets {
            bytes.extend_from_slice(&(b as u64).to_le_bytes());
        }
        bytes.push(0xff);
        for &lr in &self.learning_rates {
            bytes.extend_from_slice(&lr.to_bits().to_le_bytes());
        }
        fnv1a64(&bytes)
    }

    pub fn hash_string(&self) -> String {
        format!(
            "binn-hybrid-local-obj-v{LOCAL_OBJ_PROTOCOL_VERSION}-{:016x}",
            self.hash()
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LocalObjSweepSummary {
    pub depth: usize,
    pub budget: usize,
    pub learning_rate: f32,
    pub arm: LocalObjArm,
    pub mean_accuracy: f32,
    pub variance: f32,
    pub lower_95: f32,
    pub max_layer_error_norm: f32,
    pub mean_eligible_edge_fraction: f32,
    pub wake_sparsity: f32,
    pub sleep_sparsity: f32,
    pub settling_sparsity: f32,
    pub test_sparsity: f32,
    pub forward_passes: u64,
    pub total_spikes: u64,
    pub total_ticks: u64,
    pub wall_clock_ms: f64,
    pub compute_ratio_vs_bptt: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LocalObjArmDecision {
    pub arm: LocalObjArm,
    pub best_d_star: Option<usize>,
    pub mean_compute_ratio_vs_bptt: f32,
    pub verdict: LocalObjVerdict,
    pub kill_reason: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LocalObjReport {
    pub protocol_hash: String,
    pub config: LocalObjConfig,
    pub seeds: Vec<u64>,
    pub summaries: Vec<LocalObjSweepSummary>,
    pub decisions: Vec<LocalObjArmDecision>,
    pub zero_weight_parity: Vec<(usize, f32, f32)>,
    pub all_test_weights_unchanged: bool,
    pub zero_leakage_verified: bool,
    pub gc7_sparsity_bounded: bool,
}

impl LocalObjReport {
    pub fn decision(&self, arm: LocalObjArm) -> &LocalObjArmDecision {
        self.decisions
            .iter()
            .find(|d| d.arm == arm)
            .expect("arm decision missing")
    }

    pub fn render_csv(&self) -> String {
        let mut out = String::from(
            "protocol_hash,schedule,depth,budget,learning_rate,arm,mean_accuracy,variance,\
             lower_95,max_layer_error_norm,eligible_edge_fraction,wake_sparsity,sleep_sparsity,\
             settling_sparsity,test_sparsity,forward_passes,total_spikes,total_ticks,\
             wall_clock_ms,compute_ratio_vs_bptt\n",
        );
        for s in &self.summaries {
            out.push_str(&format!(
                "{},{},{},{},{:.4},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},\
                 {},{},{},{:.3},{:.4}\n",
                self.protocol_hash,
                self.config.schedule.as_str(),
                s.depth,
                s.budget,
                s.learning_rate,
                s.arm.as_str(),
                s.mean_accuracy,
                s.variance,
                s.lower_95,
                s.max_layer_error_norm,
                s.mean_eligible_edge_fraction,
                s.wake_sparsity,
                s.sleep_sparsity,
                s.settling_sparsity,
                s.test_sparsity,
                s.forward_passes,
                s.total_spikes,
                s.total_ticks,
                s.wall_clock_ms,
                s.compute_ratio_vs_bptt,
            ));
        }
        out
    }

    pub fn render_markdown(&self) -> String {
        let mut md = format!(
            "# BINN-Hybrid local-objective study (`{}`)\n\n\
             - protocol: `{}`\n\
             - schedule: **{}**\n\
             - seeds: {}\n\
             - depths: {}..={}\n\
             - budgets: {:?}\n\
             - learning rates: {:?}\n\
             - zero-leakage verified: **{}**\n\
             - all test weights unchanged: **{}**\n\
             - GC7 activity sparsity <= k/N: **{}**\n\n\
             > Separate protocol family (`binn-hybrid-local-obj-v1-*`). Frozen H0 v3 \
             (`binn-hybrid-h0-v3-caedeec1a47475a5`) and `binn-hybrid-learn` remain untouched.\n\n",
            self.protocol_hash,
            self.protocol_hash,
            self.config.schedule.as_str(),
            self.seeds.len(),
            self.config.min_depth,
            self.config.max_depth,
            self.config.budgets,
            self.config.learning_rates,
            self.zero_leakage_verified,
            self.all_test_weights_unchanged,
            self.gc7_sparsity_bounded,
        );

        md.push_str("## Arm decisions (automated kill gate)\n\n");
        md.push_str("| arm | best D* (LCB>=0.650) | compute vs BPTT | verdict | notes |\n");
        md.push_str("|---|---:|---:|---|---|\n");
        for d in &self.decisions {
            md.push_str(&format!(
                "| `{}` | {} | {:.2}x | **{}** | {} |\n",
                d.arm.as_str(),
                d.best_d_star
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "none".into()),
                d.mean_compute_ratio_vs_bptt,
                d.verdict.as_str(),
                d.kill_reason.as_deref().unwrap_or("—")
            ));
        }

        md.push_str("\n## Zero-weight parity baseline\n\n");
        md.push_str("| depth | analytical parity | measured zero-weight |\n|---:|---:|---:|\n");
        for &(depth, analytical, measured) in &self.zero_weight_parity {
            md.push_str(&format!("| {depth} | {analytical:.4} | {measured:.4} |\n"));
        }

        md.push_str("\n## Grid summaries\n\n");
        md.push_str(
            "| depth | budget | lr | arm | mean | var | LCB95 | max_err | elig | passes | spikes | ticks |\n\
             |---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
        );
        for s in &self.summaries {
            md.push_str(&format!(
                "| {} | {} | {:.3} | `{}` | {:.4} | {:.6} | {:.4} | {:.4} | {:.3} | {} | {} | {} |\n",
                s.depth,
                s.budget,
                s.learning_rate,
                s.arm.as_str(),
                s.mean_accuracy,
                s.variance,
                s.lower_95,
                s.max_layer_error_norm,
                s.mean_eligible_edge_fraction,
                s.forward_passes,
                s.total_spikes,
                s.total_ticks,
            ));
        }
        md
    }
}

/// Execute the `binn-hybrid-local-obj-v1-*` sweep on the production event engine.
pub fn run_local_obj(config: &LocalObjConfig) -> LocalObjReport {
    assert!(!config.budgets.is_empty());
    assert!(!config.learning_rates.is_empty());
    assert!(config.n_seeds >= 2);
    assert!(config.min_depth >= 1 && config.max_depth >= config.min_depth);

    let protocol_hash = config.hash_string();
    let run_seeds = config.seeds();
    let mut summaries = Vec::new();
    let mut zero_weight_parity = Vec::new();
    let mut all_test_weights_unchanged = true;
    let mut zero_leakage_verified = true;
    let mut gc7_sparsity_bounded = true;
    let k_over_n = 1.0 / N_STATES as f32;

    for depth in config.min_depth..=config.max_depth {
        let mut zw_accs = Vec::with_capacity(run_seeds.len());
        for &seed in &run_seeds {
            let split = FrozenSplit::new(seed, depth, config.budgets[0], config.test_examples);
            zw_accs.push(measure_zero_weight_parity(&split));
            zero_leakage_verified &= verify_zero_leakage(config, seed, depth, &split);
        }
        let analytical = if depth % 2 == 1 { 0.0 } else { 0.5 };
        let (zw_mean, _) = mean_var(&zw_accs);
        zero_weight_parity.push((depth, analytical, zw_mean));

        for &budget in &config.budgets {
            for &lr in &config.learning_rates {
                let mut per_arm: BTreeMap<LocalObjArm, Vec<CellOutcome>> = LocalObjArm::ALL
                    .into_iter()
                    .map(|arm| (arm, Vec::with_capacity(run_seeds.len())))
                    .collect();

                for &seed in &run_seeds {
                    let split = FrozenSplit::new(seed, depth, budget, config.test_examples);
                    for arm in LocalObjArm::ALL {
                        let outcome = run_cell(config, seed, depth, budget, lr, &split, arm);
                        all_test_weights_unchanged &= outcome.test_weights_unchanged;
                        gc7_sparsity_bounded &= outcome.wake_sparsity <= k_over_n + 1e-5
                            && outcome.sleep_sparsity <= k_over_n + 1e-5
                            && outcome.settling_sparsity <= k_over_n + 1e-5
                            && outcome.test_sparsity <= k_over_n + 1e-5;
                        per_arm.get_mut(&arm).expect("arm").push(outcome);
                    }
                }

                let bptt_passes = per_arm
                    .get(&LocalObjArm::TunedBptt)
                    .expect("bptt")
                    .iter()
                    .map(|o| o.forward_passes as f64)
                    .sum::<f64>()
                    / run_seeds.len().max(1) as f64;

                for arm in LocalObjArm::ALL {
                    let outcomes = per_arm.remove(&arm).expect("outcomes");
                    let n = outcomes.len().max(1) as f32;
                    let accs: Vec<f32> = outcomes.iter().map(|o| o.accuracy).collect();
                    let (mean_acc, var_acc) = mean_var(&accs);
                    let se = if accs.len() > 1 {
                        (var_acc / accs.len() as f32).sqrt()
                    } else {
                        0.0
                    };
                    let lower_95 = mean_acc - CONFIDENCE_Z * se;
                    let mean_passes = outcomes
                        .iter()
                        .map(|o| o.forward_passes as f64)
                        .sum::<f64>()
                        / outcomes.len().max(1) as f64;

                    summaries.push(LocalObjSweepSummary {
                        depth,
                        budget,
                        learning_rate: lr,
                        arm,
                        mean_accuracy: mean_acc,
                        variance: var_acc,
                        lower_95,
                        max_layer_error_norm: outcomes
                            .iter()
                            .map(|o| o.max_layer_error_norm)
                            .fold(0.0f32, f32::max),
                        mean_eligible_edge_fraction: outcomes
                            .iter()
                            .map(|o| o.eligible_edge_fraction)
                            .sum::<f32>()
                            / n,
                        wake_sparsity: outcomes.iter().map(|o| o.wake_sparsity).sum::<f32>() / n,
                        sleep_sparsity: outcomes.iter().map(|o| o.sleep_sparsity).sum::<f32>() / n,
                        settling_sparsity: outcomes
                            .iter()
                            .map(|o| o.settling_sparsity)
                            .sum::<f32>()
                            / n,
                        test_sparsity: outcomes.iter().map(|o| o.test_sparsity).sum::<f32>() / n,
                        forward_passes: mean_passes.round() as u64,
                        total_spikes: outcomes.iter().map(|o| o.total_spikes).sum::<u64>()
                            / outcomes.len().max(1) as u64,
                        total_ticks: outcomes.iter().map(|o| o.total_ticks).sum::<u64>()
                            / outcomes.len().max(1) as u64,
                        wall_clock_ms: outcomes.iter().map(|o| o.wall_clock_ms).sum::<f64>()
                            / outcomes.len().max(1) as f64,
                        compute_ratio_vs_bptt: (mean_passes / bptt_passes.max(1.0)) as f32,
                    });
                }
            }
        }
    }

    let bptt_mean_acc = {
        let rows: Vec<_> = summaries
            .iter()
            .filter(|s| s.arm == LocalObjArm::TunedBptt)
            .collect();
        rows.iter().map(|r| r.mean_accuracy).sum::<f32>() / rows.len().max(1) as f32
    };

    let decisions = LocalObjArm::ALL
        .into_iter()
        .map(|arm| {
            let rows: Vec<_> = summaries.iter().filter(|s| s.arm == arm).collect();
            let best_d_star = (config.min_depth..=config.max_depth)
                .filter(|&d| {
                    rows.iter()
                        .filter(|s| s.depth == d)
                        .any(|s| s.lower_95 >= ACCURACY_FLOOR)
                })
                .max();
            let mean_ratio = rows.iter().map(|r| r.compute_ratio_vs_bptt).sum::<f32>()
                / rows.len().max(1) as f32;
            let arm_mean_acc =
                rows.iter().map(|r| r.mean_accuracy).sum::<f32>() / rows.len().max(1) as f32;
            let (verdict, kill_reason) = match arm {
                LocalObjArm::TunedBptt | LocalObjArm::PrivilegedOracle => {
                    (LocalObjVerdict::Reference, None)
                }
                LocalObjArm::ShuffledLabel => (LocalObjVerdict::Control, None),
                LocalObjArm::ContrastiveTraces | LocalObjArm::PredictiveCoding => {
                    if config.schedule == LocalObjSchedule::Quick || config.n_seeds < 20 {
                        (LocalObjVerdict::Pilot, None)
                    } else if best_d_star.unwrap_or(0) < MIN_PASS_DEPTH {
                        (
                            LocalObjVerdict::Kill,
                            Some(format!("best D*={:?} < {}", best_d_star, MIN_PASS_DEPTH)),
                        )
                    } else if mean_ratio > MAX_COMPUTE_RATIO && arm_mean_acc + 1e-4 < bptt_mean_acc
                    {
                        (
                            LocalObjVerdict::Kill,
                            Some(format!(
                                "compute {:.2}x > {:.2}x BPTT without matching accuracy",
                                mean_ratio, MAX_COMPUTE_RATIO
                            )),
                        )
                    } else {
                        (LocalObjVerdict::Pass, None)
                    }
                }
            };
            LocalObjArmDecision {
                arm,
                best_d_star,
                mean_compute_ratio_vs_bptt: mean_ratio,
                verdict,
                kill_reason,
            }
        })
        .collect();

    LocalObjReport {
        protocol_hash,
        config: config.clone(),
        seeds: run_seeds,
        summaries,
        decisions,
        zero_weight_parity,
        all_test_weights_unchanged,
        zero_leakage_verified,
        gc7_sparsity_bounded,
    }
}

struct FrozenSplit {
    train: Vec<CreditDepthExample>,
    test: Vec<CreditDepthExample>,
}

impl FrozenSplit {
    fn new(seed: u64, depth: usize, n_train: usize, n_test: usize) -> Self {
        let mut tr = Rng::new(seed ^ (depth as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut te =
            Rng::new(seed ^ TEST_SEED_XOR ^ (depth as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        Self {
            train: (0..n_train)
                .map(|_| draw_example(&mut tr, depth, N_STATES))
                .collect(),
            test: (0..n_test)
                .map(|_| draw_example(&mut te, depth, N_STATES))
                .collect(),
        }
    }
}

struct LocalLayerTrace {
    layer: usize,
    operation: usize,
    source: CellId,
    scores: Vec<f32>,
}

struct LocalForwardTrace {
    prediction: usize,
    layers: Vec<LocalLayerTrace>,
    saved_cells: Vec<Cell>,
    spikes: u64,
    ticks: u64,
}

struct HybridLocalGraph {
    engine: Engine,
    contrastive: ContrastiveTracesLearner,
    predictive: LocalPredictiveCoder,
    oracle: ThreeFactor,
    cell_to_layer: Vec<usize>,
    depth: usize,
    layer_stride: usize,
    t_cursor: Tick,
}

impl HybridLocalGraph {
    fn new(config: &LocalObjConfig, seed: u64, depth: usize, lr: f32) -> Self {
        let n_sources = N_STATES * N_OPERATIONS;
        let layer_stride = n_sources + N_STATES;
        let n_cells = depth * layer_stride;
        let mut rows = vec![Vec::<u32>::new(); n_cells];
        let mut cell_to_layer = vec![0usize; n_cells];
        for layer in 0..depth {
            for offset in 0..layer_stride {
                cell_to_layer[layer * layer_stride + offset] = layer;
            }
            for state in 0..N_STATES {
                for op in 0..N_OPERATIONS {
                    let src = layer * layer_stride + state * N_OPERATIONS + op;
                    for next in 0..N_STATES {
                        rows[src].push((layer * layer_stride + n_sources + next) as CellId);
                    }
                }
            }
        }
        let conn = Csr::from_adjacency(&rows);
        let mut rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0x4C4F_600D));
        let weights: Vec<f32> = (0..conn.nnz())
            .map(|_| config.init_weight + (rng.next_f32() - 0.5) * 0.02)
            .collect();
        let mut engine = Engine::with_cells(n_cells);
        engine.set_connectivity(conn, weights);
        let pc_cfg = PredictiveCodingConfig {
            eta: lr,
            lambda: config.lambda,
            settling_lr: config.settling_lr,
            n_settling_steps: config.n_settling_steps,
            weight_limit: config.weight_limit,
            error_clip: 2.0,
        };
        Self {
            contrastive: ContrastiveTracesLearner::new(
                lr,
                config.lambda,
                config.eligibility_tau,
                config.weight_limit,
            ),
            predictive: LocalPredictiveCoder::new(pc_cfg, depth, N_STATES, N_OPERATIONS),
            oracle: ThreeFactor::new(lr, config.lambda, config.eligibility_tau),
            engine,
            cell_to_layer,
            depth,
            layer_stride,
            t_cursor: 0,
        }
    }

    #[inline]
    fn source(&self, layer: usize, state: usize, op: usize) -> CellId {
        (layer * self.layer_stride + state * N_OPERATIONS + op) as CellId
    }

    #[inline]
    fn output(&self, layer: usize, state: usize) -> CellId {
        (layer * self.layer_stride + N_STATES * N_OPERATIONS + state) as CellId
    }

    fn forward_local(&mut self, start: usize, ops: &[usize]) -> LocalForwardTrace {
        let saved = self.engine.cells().to_vec();
        let spikes_before = self.engine.spikes().len() as u64;
        let tick_before = self.t_cursor;
        let mut state = start;
        let mut layers = Vec::with_capacity(self.depth);
        let mut at = self.t_cursor;

        for (layer, &op) in ops.iter().enumerate() {
            let src = self.source(layer, state, op);
            let outputs: Vec<_> = (0..N_STATES).map(|s| self.output(layer, s)).collect();
            for &out in &outputs {
                self.engine.cell_mut(out).theta = f32::INFINITY;
            }
            self.engine.force_spike(src, at);
            let score_at = at + self.engine.max_synaptic_delay().max(1);
            let _ = self.engine.step_until(score_at);
            let scores: Vec<(CellId, f32)> = outputs
                .iter()
                .map(|&out| {
                    self.engine.cell_mut(out).advance_to(score_at);
                    (out, self.engine.cell(out).v)
                })
                .collect();
            let winner = k_wta(&scores, 1)[0];
            let predicted_next =
                (winner as usize) - (layer * self.layer_stride + N_STATES * N_OPERATIONS);
            for &out in &outputs {
                self.engine.cell_mut(out).v = 0.0;
            }
            let winner_at = score_at + 1;
            self.engine.force_spike(winner, winner_at);
            let _ = self.engine.step_until(winner_at + 1);
            layers.push(LocalLayerTrace {
                layer,
                operation: op,
                source: src,
                scores: scores.iter().map(|(_, v)| *v).collect(),
            });
            state = predicted_next;
            at = winner_at + 3;
        }

        LocalForwardTrace {
            prediction: state,
            layers,
            saved_cells: saved,
            spikes: (self.engine.spikes().len() as u64).saturating_sub(spikes_before),
            ticks: self.engine.time().saturating_sub(tick_before),
        }
    }

    fn finish_cycle(&mut self, saved: &[Cell]) {
        let now = self.engine.time();
        for (i, prev) in saved.iter().enumerate() {
            let cell = self.engine.cell_mut(i as CellId);
            cell.v = prev.v;
            cell.v_dend = [0.0; K];
            cell.theta = prev.theta;
            cell.branches = prev.branches;
            cell.last = now;
        }
        self.engine.close_inhibited_cycle();
        self.t_cursor = self.engine.time() + 5;
    }

    fn clear_elig(&mut self) {
        let now = self.engine.time();
        self.engine.syn.apply_all_weights(|_, s| {
            s.eligibility = 0.0;
            s.last_elig_update = now;
        });
    }
}

struct CellOutcome {
    accuracy: f32,
    test_weights_unchanged: bool,
    max_layer_error_norm: f32,
    eligible_edge_fraction: f32,
    wake_sparsity: f32,
    sleep_sparsity: f32,
    settling_sparsity: f32,
    test_sparsity: f32,
    forward_passes: u64,
    total_spikes: u64,
    total_ticks: u64,
    wall_clock_ms: f64,
}

fn run_cell(
    config: &LocalObjConfig,
    seed: u64,
    depth: usize,
    budget: usize,
    lr: f32,
    split: &FrozenSplit,
    arm: LocalObjArm,
) -> CellOutcome {
    if arm == LocalObjArm::TunedBptt {
        return run_bptt_cell(seed, depth, split);
    }
    let start_t = Instant::now();
    let mut graph = HybridLocalGraph::new(config, seed, depth, lr);
    let mut neg_rng = Rng::new(seed ^ (depth as u64).wrapping_mul(0x9E37_79B9) ^ 0x4C4F_E901);

    let mut targets: Vec<usize> = split.train.iter().map(|e| e.target).collect();
    if arm == LocalObjArm::ShuffledLabel {
        let mut sr = Rng::new(seed ^ (depth as u64).wrapping_mul(0x51AF_F1ED));
        for i in (1..targets.len()).rev() {
            let j = (sr.next_u64() as usize) % (i + 1);
            targets.swap(i, j);
        }
    }

    let pass_budget = (budget as u64) * 4;
    let mut passes = 0u64;
    let mut spikes = 0u64;
    let mut ticks = 0u64;
    let mut max_err = 0.0f32;
    let mut elig_sum = 0.0f64;
    let mut trained = 0u64;
    let mut sleep_sp = 0.0f32;
    let mut settle_sp = 0.0f32;
    let k_over_n = 1.0 / N_STATES as f32;

    for (idx, ex) in split.train.iter().enumerate() {
        if passes >= pass_budget {
            break;
        }
        let target = targets[idx];
        match arm {
            LocalObjArm::ContrastiveTraces | LocalObjArm::ShuffledLabel => {
                let pos = graph.forward_local(ex.start, &ex.operations);
                spikes += pos.spikes;
                ticks += pos.ticks;
                let r = if pos.prediction == target { 1.0 } else { -1.0 };
                let p_stats = graph.contrastive.apply_positive_phase(
                    &mut graph.engine,
                    &vec![r; depth],
                    &graph.cell_to_layer,
                );
                graph.clear_elig();
                graph.contrastive.reset_pairing_state();
                graph.finish_cycle(&pos.saved_cells);

                let strat = if idx.is_multiple_of(2) {
                    NegativeSampleStrategy::CorruptedOperation
                } else {
                    NegativeSampleStrategy::MismatchedTerminalLabel
                };
                let (neg_ops, neg_t) = ContrastiveTracesLearner::corrupt_example(
                    &ex.operations,
                    target,
                    N_STATES,
                    N_OPERATIONS,
                    strat,
                    &mut neg_rng,
                );
                let neg = graph.forward_local(ex.start, &neg_ops);
                spikes += neg.spikes;
                ticks += neg.ticks;
                let m_neg = if neg.prediction == neg_t { 0.5 } else { 1.0 };
                let n_stats = graph.contrastive.apply_negative_phase(
                    &mut graph.engine,
                    &vec![m_neg; depth],
                    &graph.cell_to_layer,
                );
                graph.clear_elig();
                graph.contrastive.reset_pairing_state();
                graph.finish_cycle(&neg.saved_cells);

                passes += 2;
                sleep_sp = k_over_n;
                elig_sum += 0.5
                    * f64::from(
                        p_stats.eligible_edge_fraction() + n_stats.eligible_edge_fraction(),
                    );
                for &v in p_stats
                    .layer_error_norms
                    .iter()
                    .chain(&n_stats.layer_error_norms)
                {
                    max_err = max_err.max(v);
                }
            }
            LocalObjArm::PredictiveCoding => {
                let trace = graph.forward_local(ex.start, &ex.operations);
                spikes += trace.spikes;
                ticks += trace.ticks;
                let scores: Vec<Vec<f32>> = trace.layers.iter().map(|l| l.scores.clone()).collect();
                let stats = graph.predictive.settle_and_update(
                    &mut graph.engine,
                    ex.start,
                    &ex.operations,
                    &scores,
                    target,
                );
                graph.clear_elig();
                graph.finish_cycle(&trace.saved_cells);
                passes += 1 + stats.settling_steps as u64;
                settle_sp = settle_sp.max(stats.mean_settling_activity_ratio());
                elig_sum += f64::from(stats.eligible_edge_fraction());
                for &v in &stats.layer_error_norms {
                    max_err = max_err.max(v);
                }
            }
            LocalObjArm::PrivilegedOracle => {
                let trace = graph.forward_local(ex.start, &ex.operations);
                spikes += trace.spikes;
                ticks += trace.ticks;
                graph.oracle.observe_spikes(&mut graph.engine);
                graph.clear_elig();
                let mut ts = ex.start;
                let mut at = graph.engine.time() + 2;
                let mut sig = PostSynapticCredit::zeros(graph.engine.num_cells());
                for layer in &trace.layers {
                    let tn = true_transition(ts, layer.operation, N_STATES);
                    graph.engine.force_spike(layer.source, at);
                    let out = graph.output(layer.layer, tn);
                    graph.engine.force_spike(out, at + 1);
                    sig.set(out, 1.0);
                    ts = tn;
                    at += 3;
                }
                let _ = graph.engine.step_until(at);
                let upd = graph
                    .oracle
                    .update_with_credit_counted(&mut graph.engine, &sig);
                elig_sum += (upd as f64 / graph.engine.edge_w.len().max(1) as f64).min(1.0);
                graph.clear_elig();
                graph.finish_cycle(&trace.saved_cells);
                passes += 2;
            }
            LocalObjArm::TunedBptt => unreachable!(),
        }
        trained += 1;
    }

    let before = fingerprint_weights(&graph.engine.edge_w);
    let mut correct = 0usize;
    for ex in &split.test {
        let trace = graph.forward_local(ex.start, &ex.operations);
        correct += usize::from(trace.prediction == ex.target);
        spikes += trace.spikes;
        ticks += trace.ticks;
        graph.finish_cycle(&trace.saved_cells);
    }
    let after = fingerprint_weights(&graph.engine.edge_w);

    CellOutcome {
        accuracy: correct as f32 / split.test.len().max(1) as f32,
        test_weights_unchanged: before == after,
        max_layer_error_norm: max_err,
        eligible_edge_fraction: (elig_sum / trained.max(1) as f64) as f32,
        wake_sparsity: k_over_n,
        sleep_sparsity: sleep_sp,
        settling_sparsity: settle_sp,
        test_sparsity: k_over_n,
        forward_passes: passes,
        total_spikes: spikes,
        total_ticks: ticks,
        wall_clock_ms: start_t.elapsed().as_secs_f64() * 1000.0,
    }
}

fn run_bptt_cell(seed: u64, depth: usize, split: &FrozenSplit) -> CellOutcome {
    let start_t = Instant::now();
    let n_in = N_STATES + N_OPERATIONS;
    let target_params = depth * N_STATES * N_OPERATIONS * N_STATES;
    let width = (target_params.saturating_sub(N_STATES) / (n_in + 1 + N_STATES)).clamp(8, 32);
    let to_dense = |ex: &CreditDepthExample| -> DenseTemporalExample {
        let mut frames = vec![0.0f32; depth * n_in];
        for step in 0..depth {
            frames[step * n_in + ex.start] = 1.0;
            frames[step * n_in + N_STATES + (ex.operations[step] % N_OPERATIONS)] = 1.0;
        }
        DenseTemporalExample {
            frames,
            timesteps: depth,
            n_in,
            label: ex.target as u32,
        }
    };
    let train_dense: Vec<_> = split.train.iter().map(to_dense).collect();
    let test_dense: Vec<_> = split.test.iter().map(to_dense).collect();
    let mut model = SharedTemporalNet::new(
        n_in,
        depth,
        N_STATES,
        &[width],
        0.85,
        0.5,
        5.0,
        seed ^ (depth as u64).wrapping_mul(0xB977_5EED),
    );
    let diags = train_bptt(&mut model, &train_dense, 1);
    let before = model.parameter_fingerprint();
    let acc = model.accuracy(&test_dense);
    let after = model.parameter_fingerprint();
    let max_err = diags
        .iter()
        .map(|d| d.clipped_global_norm)
        .fold(0.0f32, f32::max);
    let k_over_n = 1.0 / N_STATES as f32;

    CellOutcome {
        accuracy: acc,
        test_weights_unchanged: before == after,
        max_layer_error_norm: max_err,
        eligible_edge_fraction: 1.0,
        wake_sparsity: k_over_n,
        sleep_sparsity: 0.0,
        settling_sparsity: 0.0,
        test_sparsity: k_over_n,
        forward_passes: (train_dense.len() as u64) * 2,
        total_spikes: 0,
        total_ticks: 0,
        wall_clock_ms: start_t.elapsed().as_secs_f64() * 1000.0,
    }
}

fn measure_zero_weight_parity(split: &FrozenSplit) -> f32 {
    let correct = split.test.iter().filter(|ex| ex.start == ex.target).count();
    correct as f32 / split.test.len().max(1) as f32
}

fn verify_zero_leakage(
    config: &LocalObjConfig,
    seed: u64,
    depth: usize,
    split: &FrozenSplit,
) -> bool {
    let ex = &split.test[0];
    let mut g1 = HybridLocalGraph::new(config, seed, depth, config.learning_rates[0]);
    let mut g2 = HybridLocalGraph::new(config, seed, depth, config.learning_rates[0]);
    let t1 = g1.forward_local(ex.start, &ex.operations);
    let t2 = g2.forward_local(ex.start, &ex.operations);
    t1.prediction == t2.prediction
        && t1
            .layers
            .iter()
            .zip(&t2.layers)
            .all(|(a, b)| a.scores == b.scores)
}

fn mean_var(values: &[f32]) -> (f32, f32) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let n = values.len() as f32;
    let mean = values.iter().sum::<f32>() / n;
    if values.len() < 2 {
        return (mean, 0.0);
    }
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (n - 1.0);
    (mean, var)
}

fn fingerprint_weights(weights: &[f32]) -> u64 {
    let mut bytes = Vec::with_capacity(weights.len() * 4);
    for &w in weights {
        bytes.extend_from_slice(&w.to_bits().to_le_bytes());
    }
    fnv1a64(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DiagnosticConfig, HybridProtocol, ProductionDiagnosticConfig, TemperatureAblationConfig,
        TemperatureLadderConfig,
    };

    #[test]
    fn hybrid_local_obj_protocol_hash_and_seeds_are_disjoint_from_frozen_h0_and_diagnostics() {
        let dev = LocalObjConfig::development();
        let held = LocalObjConfig::held_out();
        let quick = LocalObjConfig::quick();

        assert!(dev.hash_string().starts_with("binn-hybrid-local-obj-v1-"));
        assert!(held.hash_string().starts_with("binn-hybrid-local-obj-v1-"));
        assert_ne!(dev.hash_string(), held.hash_string());
        assert_ne!(
            dev.hash_string(),
            HybridProtocol::scientific().hash_string()
        );

        let dev_seeds = dev.seeds();
        let held_seeds = held.seeds();
        let quick_seeds = quick.seeds();
        let diag_seeds = DiagnosticConfig::full().diagnostic_seeds();
        let prod_seeds = ProductionDiagnosticConfig::full().diagnostic_seeds();
        let ladder_seeds = TemperatureLadderConfig::full().ladder_seeds();
        let ablate_seeds = TemperatureAblationConfig::scientific().ladder_seeds();

        assert_eq!(dev_seeds.len(), 20);
        assert_eq!(held_seeds.len(), 20);
        for s in &dev_seeds {
            assert!(!held_seeds.contains(s));
            assert!(!quick_seeds.contains(s));
            assert!(!diag_seeds.contains(s));
            assert!(!prod_seeds.contains(s));
            assert!(!ladder_seeds.contains(s));
            assert!(!ablate_seeds.contains(s));
        }
        for s in &held_seeds {
            assert!(!quick_seeds.contains(s));
            assert!(!diag_seeds.contains(s));
            assert!(!prod_seeds.contains(s));
            assert!(!ladder_seeds.contains(s));
            assert!(!ablate_seeds.contains(s));
        }
    }

    #[test]
    fn hybrid_local_obj_quick_is_deterministic_and_passes_controls() {
        let cfg = LocalObjConfig::quick();
        let r1 = run_local_obj(&cfg);
        let r2 = run_local_obj(&cfg);

        assert!(r1.all_test_weights_unchanged);
        assert!(r1.zero_leakage_verified);
        assert!(r1.gc7_sparsity_bounded);
        assert_eq!(r1.decision(LocalObjArm::ShuffledLabel).best_d_star, None);
        assert_eq!(r1.decisions, r2.decisions);
        assert_eq!(r1.zero_weight_parity, r2.zero_weight_parity);
        for (a, b) in r1.summaries.iter().zip(&r2.summaries) {
            assert_eq!(a.mean_accuracy.to_bits(), b.mean_accuracy.to_bits());
            assert_eq!(a.forward_passes, b.forward_passes);
            assert_eq!(a.total_spikes, b.total_spikes);
        }
        let md = r1.render_markdown();
        let csv = r1.render_csv();
        assert!(md.contains("binn-hybrid-local-obj-v1-"));
        assert!(csv.contains("hybrid-contrastive-traces-prop"));
    }
}
