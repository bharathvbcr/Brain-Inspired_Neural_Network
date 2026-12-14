//! Unified runners for `online-one-pass` and `few-shot-episodes` benchmarks.
//!
//! Enforces:
//! - Parameter-count parity across `ThreeFactor` and every baseline arm.
//! - Anti-degeneracy auditing via [`ReadoutAudit::new_multiclass`] and
//!   [`StimulusProbe`].
//! - GC7 structured logging via [`StructuredLogger::emit_results`] with
//!   `activity_sparsity` populated for every replicate.
//! - Disjoint [`WorkCounters`] and [`ActivityComputeAccount`] accounting.
//! - Automated verdicts strictly from [`Verdict::evaluate`] (never hardcoded).

use std::fmt::Write as _;

use binn_data::{
    load_shd_split, synthesize_few_shot_pool, ActivityComputeAccount, FewShotConfig,
    FewShotEpisodeGenerator, Metrics, OnePassStream, OnlineSample, RateAccessibility,
    TemporalOrderSplit, WorkCosts, WorkCounters, TEMPORAL_DIFFICULTIES,
};
use binn_learn::{
    FewShotOnlineBpttBaseline, FewShotProtoNetBaseline, OnlineOtttBaseline, OnlineSgdBaseline,
    OnlineSlttBaseline, OnlineSurrogateBpttBaseline, OnlineThreeFactorLif, OnlineWorkStats,
    FEW_SHOT_KSHOT_BPTT_LABEL, FEW_SHOT_PROTONET_LABEL, ONLINE_BPTT_LABEL, ONLINE_OTTT_LABEL,
    ONLINE_SGD_LABEL, ONLINE_SLTT_LABEL,
};

use crate::guards::{wilson_interval, ReadoutAudit, StimulusProbe, Verdict, Z_95};
use crate::logging::{RunLog, StructuredLogger};
use crate::online_bench_config::{FewShotBenchConfig, OnlineDatasetSource, OnlineOnePassConfig};

pub const ONLINE_THREE_FACTOR_LABEL: &str = "THREE_FACTOR_LOCAL";

/// Aggregated metrics for one arm in either benchmark.
#[derive(Clone, Debug)]
pub struct OnlineArmSummary {
    pub arm: String,
    pub param_count: usize,
    pub memory_scaling: &'static str,
    pub peak_memory_bytes: usize,
    pub accuracy: f32,
    pub aulc: f32,
    pub wilson_lcb95: f32,
    pub wilson_ucb95: f32,
    pub activity_sparsity: f32,
    pub work: WorkCounters,
    pub activity_account: ActivityComputeAccount,
    pub audit: ReadoutAudit,
    pub verdict: Verdict,
}

/// Complete report for `online-one-pass`.
#[derive(Clone, Debug)]
pub struct OnlineOnePassReport {
    pub config: OnlineOnePassConfig,
    pub config_hash: String,
    pub n_in: usize,
    pub timesteps: usize,
    pub n_classes: usize,
    pub n_stream_samples: usize,
    pub param_count: usize,
    pub arms: Vec<OnlineArmSummary>,
    pub run_logs: Vec<String>,
}

/// Complete per-K block inside `few-shot-episodes`.
#[derive(Clone, Debug)]
pub struct FewShotKBlock {
    pub k_shot: usize,
    pub floor: f32,
    pub arms: Vec<OnlineArmSummary>,
}

/// Complete report for `few-shot-episodes`.
#[derive(Clone, Debug)]
pub struct FewShotBenchReport {
    pub config: FewShotBenchConfig,
    pub config_hash: String,
    pub n_in: usize,
    pub timesteps: usize,
    pub param_count: usize,
    pub blocks: Vec<FewShotKBlock>,
    pub run_logs: Vec<String>,
}

fn to_work_counters(w: OnlineWorkStats) -> WorkCounters {
    WorkCounters {
        source_spikes: w.source_spikes,
        synaptic_deliveries: w.synaptic_deliveries,
        cell_updates: w.cell_updates,
        plasticity_updates: w.plasticity_updates,
    }
}

fn accumulate_work(dst: &mut WorkCounters, src: WorkCounters) {
    dst.source_spikes = dst.source_spikes.saturating_add(src.source_spikes);
    dst.synaptic_deliveries = dst
        .synaptic_deliveries
        .saturating_add(src.synaptic_deliveries);
    dst.cell_updates = dst.cell_updates.saturating_add(src.cell_updates);
    dst.plasticity_updates = dst
        .plasticity_updates
        .saturating_add(src.plasticity_updates);
}

/// Area Under the Prequential Learning Curve (mean cumulative accuracy).
pub fn compute_aulc(correct_flags: &[bool]) -> f32 {
    if correct_flags.is_empty() {
        return 0.0;
    }
    let mut hits = 0usize;
    let mut sum = 0.0f64;
    for (idx, &ok) in correct_flags.iter().enumerate() {
        if ok {
            hits += 1;
        }
        sum += hits as f64 / (idx + 1) as f64;
    }
    (sum / correct_flags.len() as f64) as f32
}

fn load_one_pass_samples(
    cfg: &OnlineOnePassConfig,
    seed: u64,
) -> Result<(OnePassStream, usize, usize, usize), String> {
    match &cfg.dataset {
        OnlineDatasetSource::SyntheticFixture => {
            let per_class = (cfg.synthetic_samples / cfg.synthetic_n_classes).max(4);
            let pool = synthesize_few_shot_pool(
                cfg.synthetic_n_classes,
                per_class,
                cfg.synthetic_t,
                cfg.synthetic_n_in,
                seed ^ 0x5717_0001,
            );
            let stream = OnePassStream::from_samples(pool, cfg.synthetic_n_classes, seed);
            let n_in = stream.n_in();
            let t = stream.timesteps();
            let nc = stream.n_classes();
            Ok((stream, n_in, t, nc))
        }
        OnlineDatasetSource::TemporalOrderAccessible => {
            let n_train = cfg.synthetic_samples.div_ceil(4) * 4;
            let split = TemporalOrderSplit::generate_with_rate_accessibility(
                n_train.max(8),
                8,
                TEMPORAL_DIFFICULTIES[0],
                seed ^ 0x7E0A_0001,
                RateAccessibility::Accessible,
            )?;
            let stream = OnePassStream::from_temporal_order_split(&split, false, seed);
            let n_in = stream.n_in();
            let t = stream.timesteps();
            let nc = stream.n_classes();
            Ok((stream, n_in, t, nc))
        }
        OnlineDatasetSource::ShdDir(dir) => {
            let split = load_shd_split(dir)?;
            let stream = OnePassStream::from_shd_split(&split, seed);
            let n_in = stream.n_in();
            let t = stream.timesteps();
            let nc = stream.n_classes();
            Ok((stream, n_in, t, nc))
        }
    }
}

/// Run the unified single-pass (`epochs = 1`, `batch_size = 1`) streaming benchmark.
pub fn run_online_one_pass(cfg: &OnlineOnePassConfig) -> Result<OnlineOnePassReport, String> {
    let config_hash = cfg.config_hash();
    let seeds = cfg.seeds();
    let mut logger = StructuredLogger::new();

    // Probe geometry from first seed.
    let (probe_stream, n_in, timesteps, n_classes) = load_one_pass_samples(cfg, seeds[0])?;
    let n_stream_samples = probe_stream.total_samples();
    let expected_params = cfg.hidden * n_in + n_classes * cfg.hidden + n_classes;

    let arm_defs: [(&str, &'static str); 5] = [
        (ONLINE_THREE_FACTOR_LABEL, "O(1)"),
        (ONLINE_OTTT_LABEL, "O(1)"),
        (ONLINE_SLTT_LABEL, "O(1)"),
        (ONLINE_SGD_LABEL, "O(1)"),
        (ONLINE_BPTT_LABEL, "O(T)"),
    ];

    struct ArmAccum {
        preds: Vec<u32>,
        truths: Vec<u32>,
        probe: StimulusProbe,
        aulc_sum: f32,
        sparsity_sum: f32,
        sparsity_n: usize,
        work: WorkCounters,
        peak_mem: usize,
        param_count: usize,
    }

    let mut accums: Vec<ArmAccum> = (0..arm_defs.len())
        .map(|_| ArmAccum {
            preds: Vec::new(),
            truths: Vec::new(),
            probe: StimulusProbe::new(),
            aulc_sum: 0.0,
            sparsity_sum: 0.0,
            sparsity_n: 0,
            work: WorkCounters::default(),
            peak_mem: 0,
            param_count: expected_params,
        })
        .collect();

    for &seed in &seeds {
        let (stream, s_n_in, s_t, s_nc) = load_one_pass_samples(cfg, seed)?;
        assert_eq!(s_n_in, n_in);
        assert_eq!(s_t, timesteps);
        assert_eq!(s_nc, n_classes);
        assert_eq!(stream.epochs(), 1);
        assert_eq!(stream.batch_size(), 1);
        assert_eq!(stream.replay_buffer_len(), 0);
        let samples: Vec<OnlineSample> = stream.collect();

        let mut tf = OnlineThreeFactorLif::new(
            n_in, cfg.hidden, n_classes, cfg.lr, cfg.lambda, cfg.beta, seed,
        );
        let mut ottt = OnlineOtttBaseline::new(n_in, cfg.hidden, n_classes, cfg.lr, cfg.beta, seed);
        let mut sltt = OnlineSlttBaseline::new(n_in, cfg.hidden, n_classes, cfg.lr, cfg.beta, seed);
        let mut sgd = OnlineSgdBaseline::new(n_in, cfg.hidden, n_classes, cfg.lr, cfg.beta, seed);
        let mut bptt =
            OnlineSurrogateBpttBaseline::new(n_in, cfg.hidden, n_classes, cfg.lr, cfg.beta, seed);

        // Enforce parameter-count parity across all arms.
        assert_eq!(tf.param_count(), expected_params);
        assert_eq!(ottt.param_count(), expected_params);
        assert_eq!(sltt.param_count(), expected_params);
        assert_eq!(sgd.param_count(), expected_params);
        assert_eq!(bptt.param_count(), expected_params);

        let mut per_arm_flags: [Vec<bool>; 5] = Default::default();
        let mut per_arm_sp: [f32; 5] = [0.0; 5];
        let mut per_arm_work: [WorkCounters; 5] = [WorkCounters::default(); 5];

        for sample in &samples {
            let outcomes = [
                tf.step_online(&sample.frames, sample.t, sample.label),
                ottt.step_online(&sample.frames, sample.t, sample.label),
                sltt.step_online(&sample.frames, sample.t, sample.label),
                sgd.step_online(&sample.frames, sample.t, sample.label),
                bptt.step_online(&sample.frames, sample.t, sample.label),
            ];
            let mems = [
                tf.resident_bytes(),
                ottt.resident_bytes(),
                sltt.resident_bytes(),
                sgd.resident_bytes(),
                bptt.peak_resident_bytes(sample.t),
            ];

            for (idx, (out, mem)) in outcomes.into_iter().zip(mems).enumerate() {
                let acc = &mut accums[idx];
                acc.preds.push(out.predicted);
                acc.truths.push(sample.label);
                acc.probe.observe_f32(&out.hidden_rates);
                acc.sparsity_sum += out.activity_sparsity;
                acc.sparsity_n += 1;
                let wc = to_work_counters(out.work);
                accumulate_work(&mut acc.work, wc);
                accumulate_work(&mut per_arm_work[idx], wc);
                acc.peak_mem = acc.peak_mem.max(mem);
                per_arm_flags[idx].push(out.predicted == sample.label);
                per_arm_sp[idx] += out.activity_sparsity;
            }
        }

        for idx in 0..5 {
            let seed_correct = per_arm_flags[idx].iter().filter(|&&ok| ok).count();
            let seed_acc = seed_correct as f32 / samples.len().max(1) as f32;
            let seed_sp = (per_arm_sp[idx] / samples.len().max(1) as f32).clamp(0.0, 1.0);
            let aulc = compute_aulc(&per_arm_flags[idx]);
            accums[idx].aulc_sum += aulc;

            let account = Metrics::activity_compute_account(
                per_arm_work[idx],
                WorkCosts::unit(),
                cfg.hidden,
                seed_sp,
            );
            let mut log = RunLog::new(&config_hash, seed, arm_defs[idx].0)
                .with_activity_sparsity(seed_sp)
                .with_f5_account(
                    account.event_work,
                    account.naive_activity_work,
                    account.work_vs_activity_ratio,
                    per_arm_work[idx].source_spikes,
                    per_arm_work[idx].synaptic_deliveries,
                );
            log.accuracy = seed_acc;
            log.note = format!("aulc={aulc:.4}");
            logger
                .emit_results(&log)
                .map_err(|e| format!("GC7 emit failed: {e}"))?;
        }
    }

    let harness_valid = !cfg.quick || cfg.n_seeds > 0;
    let is_pilot = cfg.quick || cfg.n_seeds < cfg.required_scientific_seeds;

    let mut arms = Vec::with_capacity(arm_defs.len());
    for (idx, (name, mem_scale)) in arm_defs.iter().enumerate() {
        let acc = &accums[idx];
        let audit = ReadoutAudit::new_multiclass(&acc.preds, &acc.truths, Some(&acc.probe));
        let (lcb, ucb) = wilson_interval(audit.n_correct, audit.n, Z_95);
        let mean_sp = (acc.sparsity_sum / acc.sparsity_n.max(1) as f32).clamp(0.0, 1.0);
        let mean_aulc = acc.aulc_sum / seeds.len().max(1) as f32;
        let activity_account =
            Metrics::activity_compute_account(acc.work, WorkCosts::unit(), cfg.hidden, mean_sp);

        // Compute verdict strictly through Verdict::evaluate.
        let mut verdict = Verdict::evaluate(&audit, cfg.min_prequential_accuracy, harness_valid);
        if verdict == Verdict::Pass && mean_aulc < cfg.min_aulc {
            verdict = Verdict::Fail;
        }
        if is_pilot && matches!(verdict, Verdict::Pass | Verdict::Fail) {
            verdict = Verdict::Underpowered;
        }

        arms.push(OnlineArmSummary {
            arm: (*name).into(),
            param_count: acc.param_count,
            memory_scaling: mem_scale,
            peak_memory_bytes: acc.peak_mem,
            accuracy: audit.accuracy,
            aulc: mean_aulc,
            wilson_lcb95: lcb,
            wilson_ucb95: ucb,
            activity_sparsity: mean_sp,
            work: acc.work,
            activity_account,
            audit,
            verdict,
        });
    }

    Ok(OnlineOnePassReport {
        config: cfg.clone(),
        config_hash,
        n_in,
        timesteps,
        n_classes,
        n_stream_samples,
        param_count: expected_params,
        arms,
        run_logs: logger.lines().to_vec(),
    })
}

impl OnlineOnePassReport {
    /// Render a markdown report with zero hardcoded verdict literals.
    pub fn render_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Online One-Pass Streaming Benchmark Report");
        let _ = writeln!(out);
        let _ = writeln!(out, "- Config hash: `{}`", self.config_hash);
        let _ = writeln!(out, "- Dataset: `{}`", self.config.dataset.id());
        let _ = writeln!(
            out,
            "- Schedule: `{}` (seeds={}, required_scientific_seeds={}, epochs=1, batch_size=1)",
            if self.config.quick {
                "quick-pilot"
            } else {
                "scientific"
            },
            self.config.n_seeds,
            self.config.required_scientific_seeds
        );
        let _ = writeln!(
            out,
            "- Geometry: `N_IN={}`, `T={}`, `H={}`, `C={}`, `stream_samples={}`, `params={}` (matched across all arms)",
            self.n_in,
            self.timesteps,
            self.config.hidden,
            self.n_classes,
            self.n_stream_samples,
            self.param_count
        );
        let _ = writeln!(
            out,
            "- Preregistered bars: `prequential_accuracy >= {:.4}`, `AULC >= {:.4}`",
            self.config.min_prequential_accuracy, self.config.min_aulc
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Arm | Params | Mem | Peak Bytes | Prequential Acc | 95% Wilson CI | AULC | Activity Sparsity | Total Work | Verdict |"
        );
        let _ = writeln!(out, "|---|---:|---|---:|---:|---|---:|---:|---:|---|");
        for arm in &self.arms {
            let verdict_label = arm.verdict.label();
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {:.4} | [{:.4}, {:.4}] | {:.4} | {:.4} | {:.0} | {} |",
                arm.arm,
                arm.param_count,
                arm.memory_scaling,
                arm.peak_memory_bytes,
                arm.accuracy,
                arm.wilson_lcb95,
                arm.wilson_ucb95,
                arm.aulc,
                arm.activity_sparsity,
                arm.activity_account.event_work,
                verdict_label
            );
        }
        let _ = writeln!(out);
        let _ = writeln!(out, "## Readout Audit");
        let _ = writeln!(out);
        let _ = writeln!(out, "{}", ReadoutAudit::markdown_header());
        for arm in &self.arms {
            let _ = writeln!(out, "{}", arm.audit.markdown_row(&arm.arm));
        }
        out
    }
}

fn load_few_shot_pool(
    cfg: &FewShotBenchConfig,
    seed: u64,
) -> Result<(Vec<OnlineSample>, FewShotConfig), String> {
    match &cfg.dataset {
        OnlineDatasetSource::ShdDir(dir) => {
            let split = load_shd_split(dir)?;
            let mut pool = Vec::with_capacity(split.train.len() + split.test.len());
            for (idx, s) in split.train.iter().chain(split.test.iter()).enumerate() {
                pool.push(OnlineSample {
                    frames: s.frames.clone(),
                    t: s.t,
                    n_in: s.n_in,
                    label: s.label,
                    source_index: idx,
                });
            }
            let half = split.n_classes / 2;
            let fs_cfg = FewShotConfig {
                n_way: cfg.n_way,
                k_shot: cfg.k_shots[0],
                q_query: cfg.q_query,
                meta_train_classes: (0..half as u32).collect(),
                meta_test_classes: (half as u32..split.n_classes as u32).collect(),
            };
            Ok((pool, fs_cfg))
        }
        OnlineDatasetSource::SyntheticFixture | OnlineDatasetSource::TemporalOrderAccessible => {
            let pool = synthesize_few_shot_pool(
                cfg.synthetic_n_classes,
                cfg.synthetic_samples_per_class,
                cfg.synthetic_t,
                cfg.synthetic_n_in,
                seed ^ 0xFE54_7001,
            );
            let half = cfg.synthetic_n_classes / 2;
            let fs_cfg = FewShotConfig {
                n_way: cfg.n_way,
                k_shot: cfg.k_shots[0],
                q_query: cfg.q_query,
                meta_train_classes: (0..half as u32).collect(),
                meta_test_classes: (half as u32..cfg.synthetic_n_classes as u32).collect(),
            };
            Ok((pool, fs_cfg))
        }
    }
}

/// Run the N-way K-shot episodic adaptation benchmark across all configured `k_shots`.
pub fn run_few_shot_episodes(cfg: &FewShotBenchConfig) -> Result<FewShotBenchReport, String> {
    let config_hash = cfg.config_hash();
    let seeds = cfg.seeds();
    let mut logger = StructuredLogger::new();

    let (probe_pool, _) = load_few_shot_pool(cfg, seeds[0])?;
    let n_in = probe_pool[0].n_in;
    let timesteps = probe_pool[0].t;
    let expected_params = cfg.hidden * n_in + cfg.n_way * cfg.hidden + cfg.n_way;

    let arm_defs: [(&str, &'static str); 3] = [
        (ONLINE_THREE_FACTOR_LABEL, "O(1)"),
        (FEW_SHOT_PROTONET_LABEL, "O(1)"),
        (FEW_SHOT_KSHOT_BPTT_LABEL, "O(T)"),
    ];
    let is_pilot = cfg.quick || cfg.n_seeds < cfg.required_scientific_seeds;

    let mut blocks = Vec::with_capacity(cfg.k_shots.len());

    for &k_shot in &cfg.k_shots {
        let floor = cfg.floor_for_k(k_shot);

        struct FsAccum {
            preds: Vec<u32>,
            truths: Vec<u32>,
            probe: StimulusProbe,
            sparsity_sum: f32,
            sparsity_n: usize,
            work: WorkCounters,
            peak_mem: usize,
        }

        let mut accums: Vec<FsAccum> = (0..3)
            .map(|_| FsAccum {
                preds: Vec::new(),
                truths: Vec::new(),
                probe: StimulusProbe::new(),
                sparsity_sum: 0.0,
                sparsity_n: 0,
                work: WorkCounters::default(),
                peak_mem: 0,
            })
            .collect();

        for &seed in &seeds {
            let (pool, mut fs_cfg) = load_few_shot_pool(cfg, seed)?;
            fs_cfg.k_shot = k_shot;
            let mut gen = FewShotEpisodeGenerator::new(fs_cfg, pool, seed ^ (k_shot as u64))?;

            let tf_base = OnlineThreeFactorLif::new(
                n_in, cfg.hidden, cfg.n_way, cfg.lr, cfg.lambda, cfg.beta, seed,
            );
            let mut proto = FewShotProtoNetBaseline::new(n_in, cfg.hidden, cfg.n_way, seed);
            let kshot_bptt =
                FewShotOnlineBpttBaseline::new(n_in, cfg.hidden, cfg.n_way, cfg.lr, cfg.beta, seed);

            assert_eq!(tf_base.param_count(), expected_params);
            assert_eq!(proto.param_count(), expected_params);
            assert_eq!(kshot_bptt.param_count(), expected_params);

            let mut seed_hits = [0usize; 3];
            let mut seed_total = 0usize;
            let mut seed_sp = [0.0f32; 3];
            let mut seed_work = [WorkCounters::default(); 3];

            for _ in 0..cfg.n_episodes {
                let ep = gen.next_meta_test_episode();
                let support_refs: Vec<(&[f32], usize, u32)> = ep
                    .support
                    .iter()
                    .map(|s| (s.frames.as_slice(), s.t, s.episode_label))
                    .collect();
                let query_refs: Vec<(&[f32], usize)> = ep
                    .query
                    .iter()
                    .map(|s| (s.frames.as_slice(), s.t))
                    .collect();
                let query_labels: Vec<u32> = ep.query.iter().map(|s| s.episode_label).collect();
                seed_total += query_labels.len();

                // Arm 0: ThreeFactor episodic adaptation (O(1) temporal memory).
                let mut tf_ep = tf_base.clone();
                tf_ep.reset_episodic_state();
                let mut tf_work = tf_ep.adapt_support_set(&support_refs);
                let mut tf_preds = Vec::with_capacity(query_refs.len());
                let mut tf_states = Vec::with_capacity(query_refs.len());
                let mut tf_sp_sum = 0.0f32;
                for &(frames, t_len) in &query_refs {
                    let out = tf_ep.predict(frames, t_len);
                    tf_work.accumulate(out.work);
                    tf_sp_sum += out.activity_sparsity;
                    tf_preds.push(out.predicted);
                    tf_states.push(out.hidden_rates);
                }
                let tf_sp = (tf_sp_sum / query_refs.len().max(1) as f32).clamp(0.0, 1.0);
                let tf_mem = tf_ep.resident_bytes();

                // Arm 1: Nearest-centroid ProtoNet over spiking rate embeddings.
                let proto_out = proto.evaluate_episode(&support_refs, &query_refs);

                // Arm 2: K-shot online-BPTT fine-tuning.
                let bptt_out = kshot_bptt.evaluate_episode(&support_refs, &query_refs);

                let ep_results = [
                    (
                        tf_preds,
                        tf_states,
                        tf_sp,
                        to_work_counters(tf_work),
                        tf_mem,
                    ),
                    (
                        proto_out.query_predictions,
                        proto_out.query_states,
                        proto_out.activity_sparsity,
                        to_work_counters(proto_out.work),
                        proto_out.peak_memory_bytes,
                    ),
                    (
                        bptt_out.query_predictions,
                        bptt_out.query_states,
                        bptt_out.activity_sparsity,
                        to_work_counters(bptt_out.work),
                        bptt_out.peak_memory_bytes,
                    ),
                ];

                for (idx, (preds, states, sp, wc, mem)) in ep_results.into_iter().enumerate() {
                    let acc = &mut accums[idx];
                    for (&p, &y) in preds.iter().zip(query_labels.iter()) {
                        acc.preds.push(p);
                        acc.truths.push(y);
                        if p == y {
                            seed_hits[idx] += 1;
                        }
                    }
                    for st in &states {
                        acc.probe.observe_f32(st);
                    }
                    acc.sparsity_sum += sp;
                    acc.sparsity_n += 1;
                    accumulate_work(&mut acc.work, wc);
                    accumulate_work(&mut seed_work[idx], wc);
                    acc.peak_mem = acc.peak_mem.max(mem);
                    seed_sp[idx] += sp;
                }
            }

            for idx in 0..3 {
                let acc_val = seed_hits[idx] as f32 / seed_total.max(1) as f32;
                let sp_val = (seed_sp[idx] / cfg.n_episodes.max(1) as f32).clamp(0.0, 1.0);
                let account = Metrics::activity_compute_account(
                    seed_work[idx],
                    WorkCosts::unit(),
                    cfg.hidden,
                    sp_val,
                );
                let mut log = RunLog::new(
                    &config_hash,
                    seed,
                    format!("{}-{}way-{}shot", arm_defs[idx].0, cfg.n_way, k_shot),
                )
                .with_activity_sparsity(sp_val)
                .with_f5_account(
                    account.event_work,
                    account.naive_activity_work,
                    account.work_vs_activity_ratio,
                    seed_work[idx].source_spikes,
                    seed_work[idx].synaptic_deliveries,
                );
                log.accuracy = acc_val;
                logger
                    .emit_results(&log)
                    .map_err(|e| format!("GC7 emit failed: {e}"))?;
            }
        }

        let mut arms = Vec::with_capacity(3);
        for (idx, (name, mem_scale)) in arm_defs.iter().enumerate() {
            let acc = &accums[idx];
            let audit = ReadoutAudit::new_multiclass(&acc.preds, &acc.truths, Some(&acc.probe));
            let (lcb, ucb) = wilson_interval(audit.n_correct, audit.n, Z_95);
            let mean_sp = (acc.sparsity_sum / acc.sparsity_n.max(1) as f32).clamp(0.0, 1.0);
            let activity_account =
                Metrics::activity_compute_account(acc.work, WorkCosts::unit(), cfg.hidden, mean_sp);
            let mut verdict = Verdict::evaluate(&audit, floor, true);
            if is_pilot && matches!(verdict, Verdict::Pass | Verdict::Fail) {
                verdict = Verdict::Underpowered;
            }
            arms.push(OnlineArmSummary {
                arm: (*name).into(),
                param_count: expected_params,
                memory_scaling: mem_scale,
                peak_memory_bytes: acc.peak_mem,
                accuracy: audit.accuracy,
                aulc: audit.accuracy,
                wilson_lcb95: lcb,
                wilson_ucb95: ucb,
                activity_sparsity: mean_sp,
                work: acc.work,
                activity_account,
                audit,
                verdict,
            });
        }

        blocks.push(FewShotKBlock {
            k_shot,
            floor,
            arms,
        });
    }

    Ok(FewShotBenchReport {
        config: cfg.clone(),
        config_hash,
        n_in,
        timesteps,
        param_count: expected_params,
        blocks,
        run_logs: logger.lines().to_vec(),
    })
}

impl FewShotBenchReport {
    /// Render a markdown report with zero hardcoded verdict literals.
    pub fn render_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# N-Way K-Shot Few-Shot Adaptation Benchmark Report");
        let _ = writeln!(out);
        let _ = writeln!(out, "- Config hash: `{}`", self.config_hash);
        let _ = writeln!(out, "- Dataset: `{}`", self.config.dataset.id());
        let _ = writeln!(
            out,
            "- Schedule: `{}` (seeds={}, required_scientific_seeds={}, N={}, Q={}, episodes/seed={})",
            if self.config.quick {
                "quick-pilot"
            } else {
                "scientific"
            },
            self.config.n_seeds,
            self.config.required_scientific_seeds,
            self.config.n_way,
            self.config.q_query,
            self.config.n_episodes
        );
        let _ = writeln!(
            out,
            "- Geometry: `N_IN={}`, `T={}`, `H={}`, `params={}` (matched across all arms)",
            self.n_in, self.timesteps, self.config.hidden, self.param_count
        );
        let _ = writeln!(out);

        for block in &self.blocks {
            let _ = writeln!(
                out,
                "## {}-Way {}-Shot (preregistered floor >= {:.4})",
                self.config.n_way, block.k_shot, block.floor
            );
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "| Arm | Params | Mem | Peak Bytes | Query Acc | 95% Wilson CI | Activity Sparsity | Total Work | Verdict |"
            );
            let _ = writeln!(out, "|---|---:|---|---:|---:|---|---:|---:|---|");
            for arm in &block.arms {
                let verdict_label = arm.verdict.label();
                let _ = writeln!(
                    out,
                    "| {} | {} | {} | {} | {:.4} | [{:.4}, {:.4}] | {:.4} | {:.0} | {} |",
                    arm.arm,
                    arm.param_count,
                    arm.memory_scaling,
                    arm.peak_memory_bytes,
                    arm.accuracy,
                    arm.wilson_lcb95,
                    arm.wilson_ucb95,
                    arm.activity_sparsity,
                    arm.activity_account.event_work,
                    verdict_label
                );
            }
            let _ = writeln!(out);
            let _ = writeln!(out, "### Readout Audit ({}-shot)", block.k_shot);
            let _ = writeln!(out);
            let _ = writeln!(out, "{}", ReadoutAudit::markdown_header());
            for arm in &block.arms {
                let _ = writeln!(out, "{}", arm.audit.markdown_row(&arm.arm));
            }
            let _ = writeln!(out);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_online_one_pass_runs_with_gc7_and_audits() {
        let cfg = OnlineOnePassConfig::quick();
        let report = run_online_one_pass(&cfg).unwrap();
        assert_eq!(report.arms.len(), 5);
        assert_eq!(report.run_logs.len(), cfg.n_seeds * 5);
        for line in &report.run_logs {
            assert!(line.contains("activity_sparsity="));
        }
        let md = report.render_markdown();
        assert!(md.contains("THREE_FACTOR_LOCAL"));
        assert!(md.contains("ONLINE_OTTT"));
        assert!(md.contains("ONLINE_SLTT"));
    }

    #[test]
    fn quick_few_shot_runs_with_gc7_and_audits() {
        let cfg = FewShotBenchConfig::quick();
        let report = run_few_shot_episodes(&cfg).unwrap();
        assert_eq!(report.blocks.len(), 2);
        assert_eq!(report.run_logs.len(), cfg.n_seeds * 2 * 3);
        for line in &report.run_logs {
            assert!(line.contains("activity_sparsity="));
        }
        let md = report.render_markdown();
        assert!(md.contains("FEW_SHOT_PROTONET"));
        assert!(md.contains("FEW_SHOT_KSHOT_ONLINE_BPTT"));
    }
}
