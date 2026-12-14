//! Unified audited runner for streaming, continual, and few-shot meta-learning suites.
//!
//! Enforces:
//! - Move-only single-pass (`batch_size = 1`) streams via [`NeuromorphicStream`]
//!   and [`EpisodeStream`].
//! - Pre-run parameter-count and compute-budget parity via [`verify_pre_run_parity`].
//! - Post-run O(1) temporal memory bounds via [`verify_post_run_memory`] and [`WorkCounters`].
//! - Anti-degeneracy via [`StimulusProbe`], [`ReadoutAudit`], and [`Verdict::evaluate`].
//! - GC7 `activity_sparsity` logging via [`StructuredLogger::emit_results`].

use std::fmt::Write as _;

use binn_data::{
    load_fixture, synthesize_fixture, ClassIncConfig, ClassIncrementalStream,
    ClassIncrementalStreamAdapter, EpisodeStream, FewShotEpisodeStream, Metrics,
    NeuromorphicStream, ShdSplitStream, StreamSample, WorkCounters,
};
use binn_learn::{
    EpisodicLearner, FewShotProtoBaseline, FomamlBaseline, MultiAreaOnlineLearner,
    OnlineBaselineLearner, OnlineSgdBpttBaseline, OnlineStepLearner, OtttBaseline, SlttBaseline,
    TemporalMemoryOrder, ThreeFactorOnlineLearner,
};

use crate::guards::{ReadoutAudit, StimulusProbe, Verdict};
use crate::logging::{RunLog, StructuredLogger};
use crate::online_parity::{
    format_violations, verify_post_run_memory, verify_pre_run_parity, ArmBudgetSpec,
    ParityTolerance,
};

/// Declarative online / few-shot benchmark protocol preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnlineProtocol {
    OnePassShd,
    FewShot5w1s,
    FewShot5w5s,
    ContinualStream,
}

impl OnlineProtocol {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "one-pass-shd" => Ok(Self::OnePassShd),
            "few-shot-5w1s" => Ok(Self::FewShot5w1s),
            "few-shot-5w5s" => Ok(Self::FewShot5w5s),
            "continual-stream" => Ok(Self::ContinualStream),
            other => Err(format!(
                "unknown protocol `{other}`; expected one of: \
                 one-pass-shd, few-shot-5w1s, few-shot-5w5s, continual-stream"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnePassShd => "one-pass-shd",
            Self::FewShot5w1s => "few-shot-5w1s",
            Self::FewShot5w5s => "few-shot-5w5s",
            Self::ContinualStream => "continual-stream",
        }
    }

    /// Preregistered accuracy floor for this protocol (see `results/PREREG_*.md`).
    pub const fn default_accuracy_floor(self) -> f32 {
        match self {
            Self::OnePassShd => 0.15,
            Self::FewShot5w1s => 0.35,
            Self::FewShot5w5s => 0.50,
            Self::ContinualStream => 0.40,
        }
    }

    /// Preregistered cross-entropy loss bar for this protocol.
    pub const fn default_loss_bar(self) -> f32 {
        match self {
            Self::OnePassShd => 3.00,
            Self::FewShot5w1s => 1.60,
            Self::FewShot5w5s => 1.35,
            Self::ContinualStream => 1.40,
        }
    }
}

/// Configuration for [`OnlineSuiteRunner`].
#[derive(Clone, Debug)]
pub struct OnlineSuiteConfig {
    pub protocol: OnlineProtocol,
    pub quick: bool,
    pub seeds: Vec<u64>,
    pub n_hidden: usize,
    pub parity_tolerance: ParityTolerance,
    pub accuracy_floor: f32,
    pub loss_bar: f32,
}

impl OnlineSuiteConfig {
    /// Build a default config for `protocol` in either `--quick` (CI fixture) or scientific mode.
    pub fn for_protocol(protocol: OnlineProtocol, quick: bool) -> Self {
        let seeds = if quick {
            vec![101, 202]
        } else {
            (0..10).map(|i| 1000 + i * 97).collect()
        };
        let n_hidden = if quick { 32 } else { 64 };
        Self {
            protocol,
            quick,
            seeds,
            n_hidden,
            parity_tolerance: ParityTolerance::default(),
            accuracy_floor: protocol.default_accuracy_floor(),
            loss_bar: protocol.default_loss_bar(),
        }
    }

    /// Deterministic FNV-1a config hash for provenance logging.
    pub fn config_hash(&self) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in self.protocol.as_str().as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        for word in [
            self.quick as u64,
            self.n_hidden as u64,
            self.seeds.len() as u64,
            self.accuracy_floor.to_bits() as u64,
            self.loss_bar.to_bits() as u64,
        ] {
            h ^= word;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        for &s in &self.seeds {
            h ^= s;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        format!("online-{}-{h:016x}", self.protocol.as_str())
    }
}

/// Aggregated result for one arm across all configured seeds.
#[derive(Clone, Debug)]
pub struct OnlineArmResult {
    pub arm_name: String,
    pub is_baseline: bool,
    pub param_count: usize,
    pub ops_per_step: usize,
    pub temporal_memory_order: TemporalMemoryOrder,
    pub mean_accuracy: f32,
    pub mean_loss: f32,
    pub mean_forgetting: Option<f32>,
    pub activity_sparsity: f32,
    pub work: WorkCounters,
    pub readout_audit: ReadoutAudit,
    pub verdict: Verdict,
    pub run_logs: Vec<String>,
}

/// Complete audited report emitted by [`OnlineSuiteRunner::run`].
#[derive(Clone, Debug)]
pub struct OnlineSuiteReport {
    pub protocol: OnlineProtocol,
    pub config_hash: String,
    pub quick: bool,
    pub seeds: Vec<u64>,
    pub parity_verified: bool,
    pub memory_verified: bool,
    pub accuracy_floor: f32,
    pub loss_bar: f32,
    pub arms: Vec<OnlineArmResult>,
}

impl OnlineSuiteReport {
    /// Render a markdown summary with computed verdicts (no hardcoded literals).
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            &mut out,
            "# Online Suite Report — `{}` ({})\n",
            self.protocol.as_str(),
            if self.quick {
                "quick / CI fixture"
            } else {
                "scientific"
            }
        );
        let _ = writeln!(&mut out, "- **Config hash:** `{}`", self.config_hash);
        let _ = writeln!(&mut out, "- **Seeds:** `{:?}`", self.seeds);
        let _ = writeln!(
            &mut out,
            "- **Pre-run parity verified:** `{}`",
            self.parity_verified
        );
        let _ = writeln!(
            &mut out,
            "- **Post-run O(1) memory verified:** `{}`",
            self.memory_verified
        );
        let _ = writeln!(
            &mut out,
            "- **Preregistered bars:** accuracy >= `{:.2}`, loss <= `{:.2}`\n",
            self.accuracy_floor, self.loss_bar
        );
        let _ = writeln!(
            &mut out,
            "| Arm | Kind | Params | Ops/Step | Mem Order | Step Bytes | Peak Temporal Bytes | Accuracy | Loss | Forgetting | Sparsity | Verdict |"
        );
        let _ = writeln!(
            &mut out,
            "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"
        );
        for arm in &self.arms {
            let kind = if arm.is_baseline {
                "baseline"
            } else {
                "production"
            };
            let forget = arm
                .mean_forgetting
                .map(|f| format!("{f:.4}"))
                .unwrap_or_else(|| "n/a".to_string());
            let _ = writeln!(
                &mut out,
                "| {} | {} | {} | {} | {} | {} | {} | {:.4} | {:.4} | {} | {:.4} | {} |",
                arm.arm_name,
                kind,
                arm.param_count,
                arm.ops_per_step,
                arm.temporal_memory_order.label(),
                arm.work.step_state_bytes,
                arm.work.peak_temporal_bytes,
                arm.mean_accuracy,
                arm.mean_loss,
                forget,
                arm.activity_sparsity,
                arm.verdict.label(),
            );
        }
        let _ = writeln!(&mut out, "\n## Readout Audit\n");
        let _ = writeln!(&mut out, "{}", ReadoutAudit::markdown_header());
        for arm in &self.arms {
            let _ = writeln!(
                &mut out,
                "{}",
                arm.readout_audit.markdown_row(&arm.arm_name)
            );
        }
        out
    }
}

/// Polymorphic wrapper unifying production (`OnlineStepLearner` + `EpisodicLearner`)
/// and GC1-exempt baseline (`OnlineBaselineLearner`) arms inside the lab harness.
enum SuiteArm {
    ThreeFactor(ThreeFactorOnlineLearner),
    MultiArea(Box<MultiAreaOnlineLearner>),
    Ottt(OtttBaseline),
    Sltt(SlttBaseline),
    OnlineSgdBptt(OnlineSgdBpttBaseline),
    ProtoNet(FewShotProtoBaseline),
    Fomaml(FomamlBaseline),
}

impl SuiteArm {
    fn is_baseline(&self) -> bool {
        !matches!(self, Self::ThreeFactor(_) | Self::MultiArea(_))
    }

    fn budget_spec(&self) -> ArmBudgetSpec {
        match self {
            Self::ThreeFactor(l) => ArmBudgetSpec {
                arm_name: l.name().to_string(),
                param_count: l.param_count(),
                ops_per_step: l.ops_per_step(),
                step_state_bytes: l.step_state_bytes(),
                peak_temporal_bytes: l.peak_temporal_bytes(),
                temporal_memory_order: l.temporal_memory_order(),
            },
            Self::MultiArea(l) => ArmBudgetSpec {
                arm_name: l.name().to_string(),
                param_count: l.param_count(),
                ops_per_step: l.ops_per_step(),
                step_state_bytes: l.step_state_bytes(),
                peak_temporal_bytes: l.peak_temporal_bytes(),
                temporal_memory_order: l.temporal_memory_order(),
            },
            Self::Ottt(l) => ArmBudgetSpec {
                arm_name: l.name().to_string(),
                param_count: l.param_count(),
                ops_per_step: l.ops_per_step(),
                step_state_bytes: l.step_state_bytes(),
                peak_temporal_bytes: l.peak_temporal_bytes(),
                temporal_memory_order: l.temporal_memory_order(),
            },
            Self::Sltt(l) => ArmBudgetSpec {
                arm_name: l.name().to_string(),
                param_count: l.param_count(),
                ops_per_step: l.ops_per_step(),
                step_state_bytes: l.step_state_bytes(),
                peak_temporal_bytes: l.peak_temporal_bytes(),
                temporal_memory_order: l.temporal_memory_order(),
            },
            Self::OnlineSgdBptt(l) => ArmBudgetSpec {
                arm_name: l.name().to_string(),
                param_count: l.param_count(),
                ops_per_step: l.ops_per_step(),
                step_state_bytes: l.step_state_bytes(),
                peak_temporal_bytes: l.peak_temporal_bytes(),
                temporal_memory_order: l.temporal_memory_order(),
            },
            Self::ProtoNet(l) => ArmBudgetSpec {
                arm_name: l.name().to_string(),
                param_count: l.param_count(),
                ops_per_step: l.ops_per_step(),
                step_state_bytes: l.step_state_bytes(),
                peak_temporal_bytes: l.peak_temporal_bytes(),
                temporal_memory_order: l.temporal_memory_order(),
            },
            Self::Fomaml(l) => ArmBudgetSpec {
                arm_name: l.name().to_string(),
                param_count: l.param_count(),
                ops_per_step: l.ops_per_step(),
                step_state_bytes: l.step_state_bytes(),
                peak_temporal_bytes: l.peak_temporal_bytes(),
                temporal_memory_order: l.temporal_memory_order(),
            },
        }
    }

    fn step_online(&mut self, frames: &[Vec<f32>], label: u32) -> binn_learn::OnlineStepOutcome {
        match self {
            Self::ThreeFactor(l) => l.predict_and_observe(frames, label),
            Self::MultiArea(l) => l.predict_and_observe(frames, label),
            Self::Ottt(l) => l.step_online(frames, label),
            Self::Sltt(l) => l.step_online(frames, label),
            Self::OnlineSgdBptt(l) => l.step_online(frames, label),
            Self::ProtoNet(l) => l.step_online(frames, label),
            Self::Fomaml(l) => l.step_online(frames, label),
        }
    }

    fn eval_only(&mut self, frames: &[Vec<f32>]) -> binn_learn::OnlineStepOutcome {
        match self {
            Self::ThreeFactor(l) => l.predict_only(frames),
            Self::MultiArea(l) => l.predict_only(frames),
            Self::Ottt(l) => l.eval_only(frames),
            Self::Sltt(l) => l.eval_only(frames),
            Self::OnlineSgdBptt(l) => l.eval_only(frames),
            Self::ProtoNet(l) => l.eval_only(frames),
            Self::Fomaml(l) => l.eval_only(frames),
        }
    }

    fn run_episode(
        &mut self,
        support: &[(&[Vec<f32>], u32)],
        query: &[(&[Vec<f32>], u32)],
        n_way: usize,
    ) -> binn_learn::EpisodeOutcome {
        match self {
            Self::ThreeFactor(l) => l.run_episode(support, query, n_way),
            Self::MultiArea(l) => l.run_episode(support, query, n_way),
            Self::Ottt(l) => l.run_episode(support, query, n_way),
            Self::Sltt(l) => l.run_episode(support, query, n_way),
            Self::OnlineSgdBptt(l) => l.run_episode(support, query, n_way),
            Self::ProtoNet(l) => l.run_episode(support, query, n_way),
            Self::Fomaml(l) => l.run_episode(support, query, n_way),
        }
    }
}

fn build_arms_for_protocol(
    protocol: OnlineProtocol,
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
    seed: u64,
) -> Vec<SuiteArm> {
    let mut arms = vec![
        SuiteArm::ThreeFactor(ThreeFactorOnlineLearner::new(
            n_in, n_hidden, n_classes, 0.08, 1e-4, 8.0, seed,
        )),
        SuiteArm::MultiArea(Box::new(MultiAreaOnlineLearner::new(
            n_in, n_hidden, n_classes, 0.06, 0.02, 1e-4, 8.0, seed,
        ))),
        SuiteArm::Ottt(OtttBaseline::new(n_in, n_hidden, n_classes, 0.08, seed)),
        SuiteArm::Sltt(SlttBaseline::new(n_in, n_hidden, n_classes, 0.08, seed)),
        SuiteArm::OnlineSgdBptt(OnlineSgdBpttBaseline::new(
            n_in, n_hidden, n_classes, 0.08, seed,
        )),
    ];
    if matches!(
        protocol,
        OnlineProtocol::FewShot5w1s | OnlineProtocol::FewShot5w5s
    ) {
        arms.push(SuiteArm::ProtoNet(FewShotProtoBaseline::new(
            n_in, n_hidden, n_classes, 0.05, seed,
        )));
        arms.push(SuiteArm::Fomaml(FomamlBaseline::new(
            n_in, n_hidden, n_classes, 0.12, 0.04, 3, seed,
        )));
    }
    arms
}

fn load_shd_streaming_fixture(
    quick: bool,
    seed: u64,
) -> (ShdSplitStream, Vec<StreamSample>, usize, usize) {
    // Prefer repo CI fixture when available and large enough for non-underpowered audit;
    // otherwise synthesize a deterministic SHD-format fixture.
    if quick {
        let base = load_fixture().ok();
        if let Some(split) = base {
            if split.test.len() >= crate::guards::MIN_EVAL_SAMPLES {
                let n_in = split.n_in;
                let n_classes = split.n_classes;
                let (stream, test) = ShdSplitStream::from_split(split);
                return (stream, test, n_in, n_classes);
            }
        }
        let split = synthesize_fixture(32, 12, 10, 60, 60, seed ^ 0x51D_0001);
        let n_in = split.n_in;
        let n_classes = split.n_classes;
        let (stream, test) = ShdSplitStream::from_split(split);
        return (stream, test, n_in, n_classes);
    }
    let split = synthesize_fixture(64, 24, 20, 200, 100, seed ^ 0x51D_0002);
    let n_in = split.n_in;
    let n_classes = split.n_classes;
    let (stream, test) = ShdSplitStream::from_split(split);
    (stream, test, n_in, n_classes)
}

/// Shared audited runner for all online streaming, continual, and few-shot presets.
pub struct OnlineSuiteRunner;

impl OnlineSuiteRunner {
    /// Execute a full online/few-shot protocol suite with parity, memory, readout, and GC7 guards.
    pub fn run(config: &OnlineSuiteConfig) -> Result<OnlineSuiteReport, String> {
        if config.seeds.is_empty() {
            return Err("OnlineSuiteConfig requires at least one seed".into());
        }
        let config_hash = config.config_hash();

        // Determine protocol dimensions once from the first seed.
        let (n_in, n_classes) = match config.protocol {
            OnlineProtocol::OnePassShd => {
                let (_, _, n_in, n_classes) =
                    load_shd_streaming_fixture(config.quick, config.seeds[0]);
                (n_in, n_classes)
            }
            OnlineProtocol::FewShot5w1s | OnlineProtocol::FewShot5w5s => (32, 5),
            OnlineProtocol::ContinualStream => {
                if config.quick {
                    (8, 4)
                } else {
                    (10, 5)
                }
            }
        };

        // Pre-run parameter-count and compute-budget parity check (rejects mismatches before running).
        let prototype_arms = build_arms_for_protocol(
            config.protocol,
            n_in,
            config.n_hidden,
            n_classes,
            config.seeds[0],
        );
        let pre_specs: Vec<ArmBudgetSpec> =
            prototype_arms.iter().map(SuiteArm::budget_spec).collect();
        verify_pre_run_parity(&pre_specs, &config.parity_tolerance)
            .map_err(|v| format!("pre-run parity check failed: {}", format_violations(&v)))?;

        let n_arms = prototype_arms.len();
        struct ArmAccum {
            name: String,
            is_baseline: bool,
            param_count: usize,
            ops_per_step: usize,
            temporal_memory_order: TemporalMemoryOrder,
            preds: Vec<u32>,
            truths: Vec<u32>,
            probe: StimulusProbe,
            loss_sum: f32,
            loss_count: usize,
            sparsity_sum: f32,
            sparsity_count: usize,
            forgetting_sum: f32,
            forgetting_count: usize,
            work: WorkCounters,
            logger: StructuredLogger,
        }

        let mut accums: Vec<ArmAccum> = prototype_arms
            .iter()
            .map(|arm| {
                let spec = arm.budget_spec();
                ArmAccum {
                    name: spec.arm_name,
                    is_baseline: arm.is_baseline(),
                    param_count: spec.param_count,
                    ops_per_step: spec.ops_per_step,
                    temporal_memory_order: spec.temporal_memory_order,
                    preds: Vec::new(),
                    truths: Vec::new(),
                    probe: StimulusProbe::new(),
                    loss_sum: 0.0,
                    loss_count: 0,
                    sparsity_sum: 0.0,
                    sparsity_count: 0,
                    forgetting_sum: 0.0,
                    forgetting_count: 0,
                    work: WorkCounters::default(),
                    logger: StructuredLogger::new(),
                }
            })
            .collect();

        for &seed in &config.seeds {
            let mut arms =
                build_arms_for_protocol(config.protocol, n_in, config.n_hidden, n_classes, seed);

            match config.protocol {
                OnlineProtocol::OnePassShd => {
                    for (arm_idx, arm) in arms.iter_mut().enumerate() {
                        let (mut stream, test_samples, _, _) =
                            load_shd_streaming_fixture(config.quick, seed);
                        let acc = &mut accums[arm_idx];
                        let mut seed_loss = 0.0f32;
                        let mut seed_n = 0usize;
                        let mut seed_sparsity = 0.0f32;

                        // Move-only single-pass consumption (`batch_size = 1`).
                        while let Some(sample) = stream.next_item() {
                            let out = arm.step_online(&sample.frames, sample.label);
                            acc.work.source_spikes += out.source_spikes;
                            acc.work.synaptic_deliveries += out.synaptic_deliveries;
                            acc.work.cell_updates += out.cell_updates;
                            acc.work.plasticity_updates += out.plasticity_updates;
                            acc.work
                                .record_step_memory(out.step_state_bytes, out.peak_temporal_bytes);
                            seed_loss += out.loss;
                            seed_sparsity += out.activity_sparsity;
                            seed_n += 1;
                        }

                        let mut seed_correct = 0usize;
                        for sample in &test_samples {
                            let out = arm.eval_only(&sample.frames);
                            acc.probe.observe_f32(&out.state_fingerprint);
                            acc.preds.push(out.predicted);
                            acc.truths.push(sample.label);
                            if out.predicted == sample.label {
                                seed_correct += 1;
                            }
                            seed_sparsity += out.activity_sparsity;
                            seed_n += 1;
                        }

                        let seed_acc = if test_samples.is_empty() {
                            0.0
                        } else {
                            seed_correct as f32 / test_samples.len() as f32
                        };
                        let sp = if seed_n == 0 {
                            0.0
                        } else {
                            seed_sparsity / seed_n as f32
                        };
                        acc.loss_sum += seed_loss;
                        acc.loss_count += seed_n.max(1);
                        acc.sparsity_sum += sp;
                        acc.sparsity_count += 1;

                        let mut log =
                            RunLog::new(&config_hash, seed, &acc.name).with_activity_sparsity(sp);
                        log.accuracy = seed_acc;
                        acc.logger
                            .emit_results(&log)
                            .map_err(|e| format!("GC7 emit_results failed: {e}"))?;
                    }
                }
                OnlineProtocol::ContinualStream => {
                    let ci_cfg = if config.quick {
                        ClassIncConfig {
                            seed,
                            n_classes: 4,
                            n_features: 8,
                            train_per_class: 18,
                            test_per_class: 15,
                            sequence_len: 4,
                            difficulty: 0.08,
                        }
                    } else {
                        ClassIncConfig {
                            seed,
                            n_classes: 5,
                            n_features: 10,
                            train_per_class: 40,
                            test_per_class: 20,
                            sequence_len: 6,
                            difficulty: 0.10,
                        }
                    };

                    for (arm_idx, arm) in arms.iter_mut().enumerate() {
                        let mut stream = ClassIncrementalStreamAdapter::new(
                            ClassIncrementalStream::new(ci_cfg.clone()),
                        );
                        let acc = &mut accums[arm_idx];
                        let mut seed_loss = 0.0f32;
                        let mut seed_steps = 0usize;
                        let mut seed_sparsity = 0.0f32;
                        let mut initial_phase_acc = vec![0.0f64; ci_cfg.n_classes];
                        let mut prev_phase = 0usize;

                        // Move-only single-pass continual stream: zero offline epochs.
                        while let Some(sample) = stream.next_item() {
                            let cur_phase = stream.current_phase();
                            if cur_phase != prev_phase {
                                // Measure immediate post-phase accuracy on `prev_phase`.
                                let probes = stream.probe_class(prev_phase as u32);
                                let hits = probes
                                    .iter()
                                    .filter(|p| arm.eval_only(&p.frames).predicted == p.label)
                                    .count();
                                initial_phase_acc[prev_phase] =
                                    hits as f64 / probes.len().max(1) as f64;
                                prev_phase = cur_phase;
                            }
                            let out = arm.step_online(&sample.frames, sample.label);
                            acc.work.source_spikes += out.source_spikes;
                            acc.work.synaptic_deliveries += out.synaptic_deliveries;
                            acc.work.cell_updates += out.cell_updates;
                            acc.work.plasticity_updates += out.plasticity_updates;
                            acc.work
                                .record_step_memory(out.step_state_bytes, out.peak_temporal_bytes);
                            seed_loss += out.loss;
                            seed_sparsity += out.activity_sparsity;
                            seed_steps += 1;
                        }
                        // Record final phase initial accuracy.
                        let last_probes = stream.probe_class(prev_phase as u32);
                        let last_hits = last_probes
                            .iter()
                            .filter(|p| arm.eval_only(&p.frames).predicted == p.label)
                            .count();
                        initial_phase_acc[prev_phase] =
                            last_hits as f64 / last_probes.len().max(1) as f64;

                        // Final held-out evaluation across all classes + forgetting.
                        let mut total_eval = 0usize;
                        let mut total_correct = 0usize;
                        let mut forget_sum = 0.0f64;
                        let mut forget_classes = 0usize;
                        for (c, &init_acc) in
                            initial_phase_acc.iter().enumerate().take(ci_cfg.n_classes)
                        {
                            let probes = stream.probe_class(c as u32);
                            let mut class_hits = 0usize;
                            for p in &probes {
                                let out = arm.eval_only(&p.frames);
                                acc.probe.observe_f32(&out.state_fingerprint);
                                acc.preds.push(out.predicted);
                                acc.truths.push(p.label);
                                if out.predicted == p.label {
                                    class_hits += 1;
                                    total_correct += 1;
                                }
                                total_eval += 1;
                                seed_sparsity += out.activity_sparsity;
                                seed_steps += 1;
                            }
                            if c + 1 < ci_cfg.n_classes {
                                let final_acc = class_hits as f64 / probes.len().max(1) as f64;
                                forget_sum += Metrics::forgetting(init_acc, final_acc);
                                forget_classes += 1;
                            }
                        }

                        let mean_forget = if forget_classes == 0 {
                            0.0
                        } else {
                            (forget_sum / forget_classes as f64) as f32
                        };
                        acc.forgetting_sum += mean_forget;
                        acc.forgetting_count += 1;

                        let seed_acc = total_correct as f32 / total_eval.max(1) as f32;
                        let sp = seed_sparsity / seed_steps.max(1) as f32;
                        acc.loss_sum += seed_loss;
                        acc.loss_count += seed_steps.max(1);
                        acc.sparsity_sum += sp;
                        acc.sparsity_count += 1;

                        let mut log =
                            RunLog::new(&config_hash, seed, &acc.name).with_activity_sparsity(sp);
                        log.accuracy = seed_acc;
                        acc.logger
                            .emit_results(&log)
                            .map_err(|e| format!("GC7 emit_results failed: {e}"))?;
                    }
                }
                OnlineProtocol::FewShot5w1s | OnlineProtocol::FewShot5w5s => {
                    let k_shot = if config.protocol == OnlineProtocol::FewShot5w1s {
                        1
                    } else {
                        5
                    };
                    let q_query = 2usize;
                    let n_episodes = if config.quick { 6 } else { 20 };
                    let pool = FewShotEpisodeStream::synthesize_pool(
                        10,
                        k_shot + q_query + 4,
                        n_in,
                        8,
                        0.08,
                        seed ^ 0xFE54_9001,
                    );

                    for (arm_idx, arm) in arms.iter_mut().enumerate() {
                        let mut ep_stream = FewShotEpisodeStream::new(
                            pool.clone(),
                            5,
                            k_shot,
                            q_query,
                            n_episodes,
                            seed,
                            config.protocol.as_str(),
                        )?;
                        let acc = &mut accums[arm_idx];
                        let mut seed_correct = 0usize;
                        let mut seed_total = 0usize;
                        let mut seed_loss = 0.0f32;
                        let mut seed_eps = 0usize;
                        let mut seed_sparsity = 0.0f32;

                        // Move-only episode consumption.
                        while let Some(ep) = ep_stream.next_episode() {
                            let sup: Vec<(&[Vec<f32>], u32)> = ep
                                .support
                                .iter()
                                .map(|s| (s.frames.as_slice(), s.label))
                                .collect();
                            let qry: Vec<(&[Vec<f32>], u32)> = ep
                                .query
                                .iter()
                                .map(|s| (s.frames.as_slice(), s.label))
                                .collect();
                            let out = arm.run_episode(&sup, &qry, ep.n_way);
                            for ((&pred, &truth), state) in out
                                .query_predictions
                                .iter()
                                .zip(out.query_truths.iter())
                                .zip(out.query_states.iter())
                            {
                                acc.probe.observe_f32(state);
                                acc.preds.push(pred);
                                acc.truths.push(truth);
                                if pred == truth {
                                    seed_correct += 1;
                                }
                                seed_total += 1;
                            }
                            acc.work.source_spikes += out.source_spikes;
                            acc.work.synaptic_deliveries += out.synaptic_deliveries;
                            acc.work.cell_updates += out.cell_updates;
                            acc.work.plasticity_updates += out.plasticity_updates;
                            acc.work
                                .record_step_memory(out.step_state_bytes, out.peak_temporal_bytes);
                            seed_loss += out.mean_loss;
                            seed_sparsity += out.activity_sparsity;
                            seed_eps += 1;
                        }

                        let seed_acc = seed_correct as f32 / seed_total.max(1) as f32;
                        let sp = seed_sparsity / seed_eps.max(1) as f32;
                        acc.loss_sum += seed_loss;
                        acc.loss_count += seed_eps.max(1);
                        acc.sparsity_sum += sp;
                        acc.sparsity_count += 1;

                        let mut log =
                            RunLog::new(&config_hash, seed, &acc.name).with_activity_sparsity(sp);
                        log.accuracy = seed_acc;
                        acc.logger
                            .emit_results(&log)
                            .map_err(|e| format!("GC7 emit_results failed: {e}"))?;
                    }
                }
            }
        }

        // Post-run O(1) temporal memory audit.
        let post_specs: Vec<ArmBudgetSpec> = accums
            .iter()
            .map(|a| ArmBudgetSpec {
                arm_name: a.name.clone(),
                param_count: a.param_count,
                ops_per_step: a.ops_per_step,
                step_state_bytes: a.work.step_state_bytes,
                peak_temporal_bytes: a.work.peak_temporal_bytes,
                temporal_memory_order: a.temporal_memory_order,
            })
            .collect();
        verify_post_run_memory(&post_specs, &config.parity_tolerance).map_err(|v| {
            format!(
                "post-run O(1) memory audit failed: {}",
                format_violations(&v)
            )
        })?;

        let mut results = Vec::with_capacity(n_arms);
        for acc in accums {
            let audit = ReadoutAudit::new_multiclass(&acc.preds, &acc.truths, Some(&acc.probe));
            let mean_loss = acc.loss_sum / acc.loss_count.max(1) as f32;
            let activity_sparsity = acc.sparsity_sum / acc.sparsity_count.max(1) as f32;
            let mean_forgetting = if acc.forgetting_count > 0 {
                Some(acc.forgetting_sum / acc.forgetting_count as f32)
            } else {
                None
            };
            let harness_valid =
                !audit.is_degenerate() && mean_loss.is_finite() && activity_sparsity.is_finite();
            let verdict = Verdict::evaluate(&audit, config.accuracy_floor, harness_valid);
            results.push(OnlineArmResult {
                arm_name: acc.name,
                is_baseline: acc.is_baseline,
                param_count: acc.param_count,
                ops_per_step: acc.ops_per_step,
                temporal_memory_order: acc.temporal_memory_order,
                mean_accuracy: audit.accuracy,
                mean_loss,
                mean_forgetting,
                activity_sparsity,
                work: acc.work,
                readout_audit: audit,
                verdict,
                run_logs: acc.logger.lines().to_vec(),
            });
        }

        Ok(OnlineSuiteReport {
            protocol: config.protocol,
            config_hash,
            quick: config.quick,
            seeds: config.seeds.clone(),
            parity_verified: true,
            memory_verified: true,
            accuracy_floor: config.accuracy_floor,
            loss_bar: config.loss_bar,
            arms: results,
        })
    }
}
