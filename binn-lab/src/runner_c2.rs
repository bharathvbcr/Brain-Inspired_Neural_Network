//! C2 / U14 harness: class-incremental continual learning (Gate G3 path).
//!
//! Opt-in only — the CLI refuses to run unless `--enable-c2` /
//! `--override-g2-for c2` (or `BINN_OVERRIDE_G2_FOR=c2`) is set.
//!
//! Production path: online three-factor + sparse assembly (no autodiff, no
//! raw-example replay). Gradient/replay baseline lives in
//! `binn_learn::c2_replay_baseline` (GC1-exempt).

use std::collections::BTreeSet;

use binn_areas::{k_wta, wire, Area, AreaRole, Phase, Pos, WiringPrior};
use binn_core::{Csr, Rng, Tick};
use binn_data::{
    ClassIncExample, ClassIncrementalStream, Encoder, LatencyEncoder, Metrics, Sample,
};
use binn_engine::{CellId, Engine};
use binn_learn::{
    C2ReplayBaseline, Modulators, PostSynapticCredit, ReplayExample, SpikingEpisodicTrace,
    SpikingSleepConsolidator, ThreeFactor, C2_REPLAY_BASELINE_LABEL,
};

use crate::c2_config::C2Config;
use crate::runner::clear_eligibility;

/// Preregistered overlap interventions (U14): mechanistic, not correlation alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapIntervention {
    /// Natural assemblies (no intervention).
    None,
    /// Shuffle which hidden cells are reserved while holding activity `k` fixed.
    ShuffleOverlap,
    /// Force high overlap with previously seen class assemblies.
    ForceHigh,
    /// Force low (near-disjoint) overlap with previously seen class assemblies.
    ForceLow,
}

impl OverlapIntervention {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ShuffleOverlap => "shuffle-overlap",
            Self::ForceHigh => "force-high",
            Self::ForceLow => "force-low",
        }
    }
}

/// Gate G3 verdict under the C2 protocol (exploratory; requires kill-gate override).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateG3Verdict {
    /// PILOT / quick schedule — not a scientific decision.
    Pilot,
    /// Local forgetting below replay baseline **and** overlap intervention
    /// moves forgetting in the predicted direction (high > low).
    Pass,
    /// Missed one or both preregistered criteria.
    Fail,
}

impl GateG3Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pilot => "PILOT",
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
        }
    }
}

/// Multi-seed spread summary (mean, sample standard deviation, min, max).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetricSpread {
    pub mean: f32,
    pub std_dev: f32,
    pub min: f32,
    pub max: f32,
}

impl MetricSpread {
    /// Compute mean, sample standard deviation, min, and max from an iterator.
    pub fn from_values(iter: impl Iterator<Item = f32>) -> Self {
        let v: Vec<f32> = iter.collect();
        if v.is_empty() {
            return Self {
                mean: 0.0,
                std_dev: 0.0,
                min: 0.0,
                max: 0.0,
            };
        }
        let n = v.len() as f32;
        let mean = v.iter().sum::<f32>() / n;
        let min = v.iter().copied().fold(f32::INFINITY, f32::min);
        let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let std_dev = if v.len() > 1 {
            let var = v.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / (n - 1.0);
            var.max(0.0).sqrt()
        } else {
            0.0
        };
        Self {
            mean,
            std_dev,
            min,
            max,
        }
    }
}

/// Per-seed C2 outcomes.
#[derive(Clone, Debug)]
pub struct C2SeedResult {
    pub seed: u64,
    /// Mean forgetting across earlier classes after the final phase (local).
    pub mean_forgetting_local: f32,
    /// Mean forgetting for the capacity/replay-matched gradient baseline.
    pub mean_forgetting_baseline: f32,
    /// Forgetting under force-high overlap intervention.
    pub forgetting_force_high: f32,
    /// Forgetting under force-low overlap intervention.
    pub forgetting_force_low: f32,
    /// Forgetting under shuffle-overlap intervention.
    pub forgetting_shuffle: f32,
    /// Natural inter-class assembly overlap (mean Jaccard across class pairs).
    pub mean_assembly_overlap: f32,
    /// Local path parameter count (nnz).
    pub n_params_local: usize,
    /// Baseline parameter count.
    pub n_params_baseline: usize,
    /// Final mean accuracy on all classes (local).
    pub final_accuracy_local: f32,
    /// Final mean accuracy on all classes (baseline).
    pub final_accuracy_baseline: f32,
    /// Mean GC7 activity sparsity (`winners / N`) logged during wake cycles.
    pub wake_activity_sparsity: f32,
    /// Mean GC7 activity sparsity (`winners / N`) logged during sleep cycles.
    pub sleep_activity_sparsity: f32,
    /// Minimum `HomeostaticRenewal::active_plastic_fraction()` observed across all phases.
    pub min_active_plastic_fraction: f32,
    /// Peak resident bytes of buffered `SpikingEpisodicTrace` events.
    pub trace_buffer_bytes: usize,
    /// Exact resident bytes of the `C2ReplayBaseline` raw-example buffer.
    pub baseline_replay_bytes: usize,
}

/// Aggregated C2 report.
#[derive(Clone, Debug)]
pub struct C2Report {
    pub config_hash: String,
    pub protocol_version: u64,
    pub kill_gate_override: bool,
    pub baseline_label: &'static str,
    pub seeds: Vec<C2SeedResult>,
    pub mean_forgetting_local: f32,
    pub mean_forgetting_baseline: f32,
    pub mean_forgetting_high: f32,
    pub mean_forgetting_low: f32,
    pub mean_forgetting_shuffle: f32,
    pub forgetting_local_spread: MetricSpread,
    pub forgetting_baseline_spread: MetricSpread,
    pub accuracy_local_spread: MetricSpread,
    pub accuracy_baseline_spread: MetricSpread,
    pub mean_wake_activity_sparsity: f32,
    pub mean_sleep_activity_sparsity: f32,
    pub min_active_plastic_fraction: f32,
    pub max_trace_buffer_bytes: usize,
    pub baseline_replay_bytes: usize,
    pub intervention_direction_ok: bool,
    pub below_baseline: bool,
    pub verdict: GateG3Verdict,
}

/// C2 experiment runner.
#[derive(Default)]
pub struct C2Runner;

impl C2Runner {
    pub fn new() -> Self {
        Self
    }

    /// Run the full C2 schedule for `config`.
    ///
    /// Panics if `kill_gate_override` is false — the CLI must set it after
    /// parsing `--enable-c2` / `--override-g2-for c2`.
    pub fn run_c2(&mut self, config: &C2Config) -> C2Report {
        assert!(
            config.kill_gate_override,
            "C2Runner::run_c2 requires kill_gate_override (CLI --enable-c2)"
        );

        let mut seeds = Vec::with_capacity(config.n_seeds);
        for seed in config.seeds() {
            seeds.push(run_c2_seed(config, seed));
        }

        let forgetting_local_spread =
            MetricSpread::from_values(seeds.iter().map(|s| s.mean_forgetting_local));
        let forgetting_baseline_spread =
            MetricSpread::from_values(seeds.iter().map(|s| s.mean_forgetting_baseline));
        let accuracy_local_spread =
            MetricSpread::from_values(seeds.iter().map(|s| s.final_accuracy_local));
        let accuracy_baseline_spread =
            MetricSpread::from_values(seeds.iter().map(|s| s.final_accuracy_baseline));

        let mean_forgetting_local = forgetting_local_spread.mean;
        let mean_forgetting_baseline = forgetting_baseline_spread.mean;
        let mean_forgetting_high = mean_f32(seeds.iter().map(|s| s.forgetting_force_high));
        let mean_forgetting_low = mean_f32(seeds.iter().map(|s| s.forgetting_force_low));
        let mean_forgetting_shuffle = mean_f32(seeds.iter().map(|s| s.forgetting_shuffle));
        let mean_wake_activity_sparsity = mean_f32(seeds.iter().map(|s| s.wake_activity_sparsity));
        let mean_sleep_activity_sparsity =
            mean_f32(seeds.iter().map(|s| s.sleep_activity_sparsity));
        let min_active_plastic_fraction = seeds
            .iter()
            .map(|s| s.min_active_plastic_fraction)
            .fold(1.0f32, f32::min);
        let max_trace_buffer_bytes = seeds
            .iter()
            .map(|s| s.trace_buffer_bytes)
            .max()
            .unwrap_or(0);
        let baseline_replay_bytes = seeds.first().map(|s| s.baseline_replay_bytes).unwrap_or(0);

        // Predicted direction: higher forced overlap → more forgetting.
        let intervention_direction_ok = mean_forgetting_high > mean_forgetting_low + 1e-6;
        let below_baseline = mean_forgetting_local < mean_forgetting_baseline - 1e-6;

        let verdict = if config.quick || config.n_seeds < config.scientific_n_seeds {
            GateG3Verdict::Pilot
        } else if below_baseline && intervention_direction_ok {
            GateG3Verdict::Pass
        } else {
            GateG3Verdict::Fail
        };

        C2Report {
            config_hash: config.hash_string(),
            protocol_version: crate::c2_config::C2_PROTOCOL_VERSION,
            kill_gate_override: config.kill_gate_override,
            baseline_label: C2_REPLAY_BASELINE_LABEL,
            seeds,
            mean_forgetting_local,
            mean_forgetting_baseline,
            mean_forgetting_high,
            mean_forgetting_low,
            mean_forgetting_shuffle,
            forgetting_local_spread,
            forgetting_baseline_spread,
            accuracy_local_spread,
            accuracy_baseline_spread,
            mean_wake_activity_sparsity,
            mean_sleep_activity_sparsity,
            min_active_plastic_fraction,
            max_trace_buffer_bytes,
            baseline_replay_bytes,
            intervention_direction_ok,
            below_baseline,
            verdict,
        }
    }

    /// Render a results markdown note.
    pub fn render_results_markdown(report: &C2Report, config: &C2Config) -> String {
        let mut md = String::new();
        md.push_str("# C2 / Gate G3 — class-incremental continual learning\n\n");
        md.push_str(
            "**Kill-gate override:** this run is an **exploratory post-G2 branch**. \
             Gate G2 FAIL under `c1-118207fbc3eaba53` still stands. C2 does **not** \
             reopen the v8 kill-gate; it requires `--enable-c2` / `--override-g2-for c2`.\n\n",
        );
        md.push_str(&format!("- config hash: `{}`\n", report.config_hash));
        md.push_str(&format!(
            "- protocol version: {}\n",
            report.protocol_version
        ));
        md.push_str(&format!(
            "- sleep consolidation: {}\n",
            config.sleep_consolidation
        ));
        md.push_str(&format!("- quick/PILOT: {}\n", config.quick));
        md.push_str(&format!("- seeds: {}\n", config.n_seeds));
        md.push_str(&format!(
            "- stream: {} classes, {} train/class, {} test/class\n",
            config.stream.n_classes, config.stream.train_per_class, config.stream.test_per_class
        ));
        md.push_str(&format!(
            "- baseline: `{}` (replay_capacity={}, lr={})\n",
            report.baseline_label, config.baseline_replay_capacity, config.baseline_lr
        ));
        md.push_str(&format!(
            "- G3 verdict: **{}**\n\n",
            report.verdict.as_str()
        ));

        md.push_str("## Summary\n\n");
        md.push_str(&format!(
            "| metric | value |\n|---|---:|\n\
             | mean forgetting (local) | {:.4} |\n\
             | mean forgetting (replay baseline) | {:.4} |\n\
             | local below baseline | {} |\n\
             | mean final accuracy (local) | {:.4} |\n\
             | mean final accuracy (replay baseline) | {:.4} |\n\
             | forgetting force-high | {:.4} |\n\
             | forgetting force-low | {:.4} |\n\
             | forgetting shuffle | {:.4} |\n\
             | intervention direction (high > low) | {} |\n\
             | wake activity sparsity (GC7, cap k/N={:.4}) | {:.4} |\n\
             | sleep activity sparsity (GC7, cap k/N={:.4}) | {:.4} |\n\
             | min active plastic fraction | {:.4} |\n\
             | trace ring buffer bytes (peak) | {} B |\n\
             | replay baseline buffer bytes ({} examples) | {} B |\n\n",
            report.mean_forgetting_local,
            report.mean_forgetting_baseline,
            report.below_baseline,
            report.accuracy_local_spread.mean,
            report.accuracy_baseline_spread.mean,
            report.mean_forgetting_high,
            report.mean_forgetting_low,
            report.mean_forgetting_shuffle,
            report.intervention_direction_ok,
            config.nominal_activity_fraction(),
            report.mean_wake_activity_sparsity,
            config.nominal_activity_fraction(),
            report.mean_sleep_activity_sparsity,
            report.min_active_plastic_fraction,
            report.max_trace_buffer_bytes,
            config.baseline_replay_capacity,
            report.baseline_replay_bytes
        ));

        md.push_str("## Multi-seed spread\n\n");
        md.push_str("| metric | mean | std | min | max |\n|---|---:|---:|---:|---:|\n");
        md.push_str(&format!(
            "| forgetting (local) | {:.4} | {:.4} | {:.4} | {:.4} |\n",
            report.forgetting_local_spread.mean,
            report.forgetting_local_spread.std_dev,
            report.forgetting_local_spread.min,
            report.forgetting_local_spread.max
        ));
        md.push_str(&format!(
            "| forgetting (replay baseline) | {:.4} | {:.4} | {:.4} | {:.4} |\n",
            report.forgetting_baseline_spread.mean,
            report.forgetting_baseline_spread.std_dev,
            report.forgetting_baseline_spread.min,
            report.forgetting_baseline_spread.max
        ));
        md.push_str(&format!(
            "| final accuracy (local) | {:.4} | {:.4} | {:.4} | {:.4} |\n",
            report.accuracy_local_spread.mean,
            report.accuracy_local_spread.std_dev,
            report.accuracy_local_spread.min,
            report.accuracy_local_spread.max
        ));
        md.push_str(&format!(
            "| final accuracy (replay baseline) | {:.4} | {:.4} | {:.4} | {:.4} |\n\n",
            report.accuracy_baseline_spread.mean,
            report.accuracy_baseline_spread.std_dev,
            report.accuracy_baseline_spread.min,
            report.accuracy_baseline_spread.max
        ));

        md.push_str("## Per-seed\n\n");
        md.push_str(
            "| seed | forget_local | forget_baseline | high | low | shuffle | overlap | acc_local | acc_base |\n",
        );
        md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for s in &report.seeds {
            md.push_str(&format!(
                "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
                s.seed,
                s.mean_forgetting_local,
                s.mean_forgetting_baseline,
                s.forgetting_force_high,
                s.forgetting_force_low,
                s.forgetting_shuffle,
                s.mean_assembly_overlap,
                s.final_accuracy_local,
                s.final_accuracy_baseline
            ));
        }
        md.push('\n');
        md.push_str(
            "## Preregistered interventions\n\n\
             - `force-high` / `force-low`: bias k-WTA toward / away from earlier class assemblies \
             while holding activity `k` fixed.\n\
             - `shuffle-overlap`: randomly reassign the reserved set at the same cardinality.\n\
             Predicted direction: **force-high forgetting > force-low forgetting**.\n\n",
        );
        let flag = if config.sleep_consolidation {
            " --sleep-consolidation"
        } else {
            ""
        };
        let default_out = if config.sleep_consolidation {
            "results/c2_g3_sleep_consolidation.md"
        } else {
            "results/c2_g3.md"
        };
        md.push_str(&format!(
            "## Full scientific schedule\n\n\
             ```bash\n\
             cargo run -p binn-lab --release --bin c2 -- --enable-c2{flag} \\\n\
               --out {default_out}\n\
             ```\n"
        ));
        md
    }
}

fn mean_f32(iter: impl Iterator<Item = f32>) -> f32 {
    let v: Vec<f32> = iter.collect();
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f32>() / v.len() as f32
    }
}

fn run_c2_seed(config: &C2Config, seed: u64) -> C2SeedResult {
    let natural = run_local_continual(config, seed, OverlapIntervention::None);
    let high = run_local_continual(config, seed, OverlapIntervention::ForceHigh);
    let low = run_local_continual(config, seed, OverlapIntervention::ForceLow);
    let shuffle = run_local_continual(config, seed, OverlapIntervention::ShuffleOverlap);
    let baseline = run_baseline_continual(config, seed);
    let baseline_replay_bytes = config.baseline_replay_capacity
        * (std::mem::size_of::<ReplayExample>()
            + config.stream.n_features * std::mem::size_of::<f32>());

    C2SeedResult {
        seed,
        mean_forgetting_local: natural.mean_forgetting,
        mean_forgetting_baseline: baseline.mean_forgetting,
        forgetting_force_high: high.mean_forgetting,
        forgetting_force_low: low.mean_forgetting,
        forgetting_shuffle: shuffle.mean_forgetting,
        mean_assembly_overlap: natural.mean_overlap,
        n_params_local: natural.n_params,
        n_params_baseline: baseline.n_params,
        final_accuracy_local: natural.final_accuracy,
        final_accuracy_baseline: baseline.final_accuracy,
        wake_activity_sparsity: natural.wake_activity_sparsity,
        sleep_activity_sparsity: natural.sleep_activity_sparsity,
        min_active_plastic_fraction: natural.min_active_plastic_fraction,
        trace_buffer_bytes: natural.trace_buffer_bytes,
        baseline_replay_bytes,
    }
}

struct ContinualOutcome {
    mean_forgetting: f32,
    mean_overlap: f32,
    final_accuracy: f32,
    n_params: usize,
    wake_activity_sparsity: f32,
    sleep_activity_sparsity: f32,
    min_active_plastic_fraction: f32,
    trace_buffer_bytes: usize,
}

/// Capped ring buffer of compressed, task-ID-free `SpikingEpisodicTrace` events.
///
/// Deduplicates identical local `fired_cells` assemblies in-place so repeated
/// consecutive trials of the same assembly do not flood the ring buffer, without
/// ever reading task IDs, class labels, or raw input features.
struct TraceRingBuffer {
    capacity: usize,
    cursor: usize,
    traces: Vec<SpikingEpisodicTrace>,
    peak_bytes: usize,
}

impl TraceRingBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            cursor: 0,
            traces: Vec::with_capacity(capacity),
            peak_bytes: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.traces.is_empty()
    }

    fn as_slice(&self) -> &[SpikingEpisodicTrace] {
        &self.traces
    }

    fn memory_bytes(&self) -> usize {
        self.traces
            .iter()
            .map(SpikingEpisodicTrace::memory_bytes)
            .sum()
    }

    fn push(&mut self, trace: SpikingEpisodicTrace) {
        if self.capacity == 0 || trace.active_synapses.is_empty() {
            return;
        }
        if let Some(slot) = self
            .traces
            .iter_mut()
            .find(|existing| existing.fired_cells == trace.fired_cells)
        {
            *slot = trace;
        } else if self.traces.len() < self.capacity {
            self.traces.push(trace);
        } else {
            let idx = self.cursor % self.capacity;
            self.traces[idx] = trace;
            self.cursor = self.cursor.wrapping_add(1);
        }
        let bytes = self.memory_bytes();
        if bytes > self.peak_bytes {
            self.peak_bytes = bytes;
        }
    }
}

/// Clears eligibility on non-afferent synapses while preserving `input -> hidden`
/// afferent eligibility across within-trial target updates (Req 5).
fn clear_non_afferent_eligibility(eng: &mut Engine, n_in: usize, hidden_end: usize) {
    let input_edge_end = eng.conn.row_ptr.get(n_in).copied().unwrap_or(0) as usize;
    let (_, conn, _, syn_table) = eng.spikes_and_topology_with_syn_mut();
    let posts = &conn.col;
    for (syn_idx, syn) in syn_table
        .as_mut_slice_keeping_delays()
        .iter_mut()
        .enumerate()
    {
        let post = posts[syn_idx] as usize;
        let is_afferent = syn_idx < input_edge_end && post >= n_in && post < hidden_end;
        if !is_afferent {
            syn.eligibility = 0.0;
        }
    }
}

fn run_baseline_continual(config: &C2Config, seed: u64) -> ContinualOutcome {
    let mut stream_cfg = config.stream.clone();
    stream_cfg.seed ^= seed;
    let mut stream = ClassIncrementalStream::new(stream_cfg);
    let n_in = config.stream.n_features;
    let n_classes = config.stream.n_classes;
    let mut baseline = C2ReplayBaseline::new(
        n_in,
        n_classes,
        config.baseline_lr,
        config.baseline_replay_capacity,
        seed,
    );

    let mut acc_after_learn = vec![0.0f32; n_classes];
    let mut forgettings = Vec::new();

    while !stream.exhausted() {
        let class = stream.phase();
        let batch = stream.drain_phase_train();
        for ex in &batch {
            baseline.observe(&ex.flat_features(), ex.label);
        }
        // Probe accuracy right after learning this class.
        let probe = stream.probe_class(class as u32);
        let probe_pairs: Vec<_> = probe.iter().map(|e| (e.flat_features(), e.label)).collect();
        acc_after_learn[class] = baseline.accuracy(&probe_pairs);

        // Forgetting on earlier classes.
        for (earlier, &initial) in acc_after_learn.iter().enumerate().take(class) {
            let p = stream.probe_class(earlier as u32);
            let pairs: Vec<_> = p.iter().map(|e| (e.flat_features(), e.label)).collect();
            let after = baseline.accuracy(&pairs);
            forgettings.push(Metrics::forgetting(initial as f64, after as f64) as f32);
        }

        if !stream.advance_phase() {
            break;
        }
    }

    let mut final_acc = 0.0f32;
    for c in 0..n_classes {
        let p = stream.probe_class(c as u32);
        let pairs: Vec<_> = p.iter().map(|e| (e.flat_features(), e.label)).collect();
        final_acc += baseline.accuracy(&pairs);
    }
    final_acc /= n_classes.max(1) as f32;

    ContinualOutcome {
        mean_forgetting: mean_f32(forgettings.into_iter()),
        mean_overlap: 0.0,
        final_accuracy: final_acc,
        n_params: baseline.n_params(),
        wake_activity_sparsity: 0.0,
        sleep_activity_sparsity: 0.0,
        min_active_plastic_fraction: 1.0,
        trace_buffer_bytes: 0,
    }
}

fn run_local_continual(
    config: &C2Config,
    seed: u64,
    intervention: OverlapIntervention,
) -> ContinualOutcome {
    let mut stream_cfg = config.stream.clone();
    stream_cfg.seed ^= seed;
    let mut stream = ClassIncrementalStream::new(stream_cfg);

    let n_in = config.stream.n_features;
    let n_hidden = config.n_hidden;
    let n_classes = config.stream.n_classes;
    let readout0 = (n_in + n_hidden) as CellId;
    let n_cells = n_in + n_hidden + n_classes;

    let mut eng = Engine::with_cells(n_cells);
    let (conn, init_w) = build_multiclass_sparse(config, seed, n_in, n_hidden, n_classes);
    let nnz = conn.nnz();
    eng.set_connectivity(conn, vec![init_w; nnz]);
    let readout_boost = (1.15 / init_w.max(1e-3)).clamp(1.0, 12.0);
    boost_readouts(&mut eng, readout0, n_classes, readout_boost);

    let mut area = Area::new(n_in as CellId..(n_in + n_hidden) as CellId, config.k_wta);
    let mut learner = ThreeFactor::new(config.eta, config.lambda, config.tau_e);
    let enc = LatencyEncoder::new(n_in, (config.stream.sequence_len as Tick).max(1), 0);

    let mut consolidator = if config.sleep_consolidation {
        let mut c = SpikingSleepConsolidator::new(n_cells, config.eta, config.eta_sleep)
            .with_afferent_bounds(n_in as u32, (n_in + n_hidden) as u32, config.afferent_w_min)
            .with_afferent_w_max(0.45)
            .with_plastic_range(n_in as u32..(n_in + n_hidden) as u32)
            .with_max_trace_synapses(config.max_trace_synapses);
        // Scale HomeostaticRenewal thresholds to the C2 afferent synaptic drive (init_w = 0.15)
        // so live Engine cells fire naturally on the earliest latency-encoded input wave.
        c.homeostasis.theta_rest = 0.12;
        c.homeostasis.theta_min = 0.04;
        c.homeostasis.theta_max = 0.35;
        c.homeostasis.delta_theta = 0.004;
        c.homeostasis.homeo_rate = 0.03;
        c.homeostasis.thresholds.fill(c.homeostasis.theta_rest);
        c.sync_thresholds_to_engine(&mut eng);
        Some(c)
    } else {
        None
    };
    let mut trace_ring = TraceRingBuffer::new(config.trace_ring_capacity);
    let mut wake_sparsity_sum = 0.0f32;
    let mut wake_cycles = 0usize;
    let mut sleep_sparsity_sum = 0.0f32;
    let mut sleep_cycles = 0usize;
    let mut min_active_plastic_fraction = 1.0f32;
    let mut trial_count = 0usize;

    let mut class_assemblies: Vec<Vec<CellId>> = vec![Vec::new(); n_classes];
    let mut acc_after_learn = vec![0.0f32; n_classes];
    let mut forgettings = Vec::new();
    let mut t_cursor: Tick = 0;
    let mut intervention_rng = Rng::new(seed ^ 0x0FE8_1AF0);

    while !stream.exhausted() {
        let class = stream.phase();
        let batch = stream.drain_phase_train();
        let mut assembly_hits: Vec<usize> = vec![0; n_hidden];

        for ex in &batch {
            let reserved = reserved_set(
                intervention,
                &class_assemblies,
                class,
                n_in,
                n_hidden,
                config.k_wta,
                &mut intervention_rng,
            );
            let before_len = area.activity.len();
            area.phase = Phase::Wake;
            let (active, _) = if let Some(ref mut cons) = consolidator {
                let res = run_multiclass_trial_consolidated(
                    &mut eng,
                    &mut learner,
                    cons,
                    &mut trace_ring,
                    &mut area,
                    &enc,
                    &ex.sequence,
                    ex.label,
                    n_in,
                    readout0,
                    n_classes,
                    t_cursor,
                    true,
                    reserved.as_ref(),
                );
                // Req 5: reset pairing state between trials in the consolidation arm.
                learner.reset_pairing_state();
                res
            } else {
                run_multiclass_trial(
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
                    reserved.as_ref(),
                )
            };
            for sample in &area.activity.samples()[before_len..] {
                wake_sparsity_sum += sample.activity_sparsity;
                wake_cycles += 1;
            }
            for &cell in &active {
                let idx = cell as usize - n_in;
                if idx < n_hidden {
                    assembly_hits[idx] += 1;
                }
            }
            t_cursor = eng.time() + 20;
            trial_count += 1;

            // Req 4: bounded offline sleep consolidation on a fixed trial cadence,
            // never triggered by phase boundaries.
            if let Some(ref mut cons) = consolidator {
                if config.sleep_cadence > 0
                    && trial_count.is_multiple_of(config.sleep_cadence)
                    && !trace_ring.is_empty()
                {
                    area.phase = Phase::Sleep;
                    let sleep_before = area.activity.len();
                    let k_cap = area.effective_k();
                    for trace in trace_ring.as_slice() {
                        let winners = trace
                            .fired_cells
                            .iter()
                            .filter(|&&c| area.contains(c))
                            .count()
                            .min(k_cap);
                        area.log_activity(winners);
                    }
                    for sample in &area.activity.samples()[sleep_before..] {
                        sleep_sparsity_sum += sample.activity_sparsity;
                        sleep_cycles += 1;
                    }
                    let _ = cons.consolidate_sleep_on_engine(&mut eng, trace_ring.as_slice());
                    area.phase = Phase::Wake;
                }
                min_active_plastic_fraction =
                    min_active_plastic_fraction.min(cons.homeostasis.active_plastic_fraction());
            }
        }

        // Record assembly as top-k most frequently active cells.
        let mut ranked: Vec<(usize, usize)> = assembly_hits
            .iter()
            .enumerate()
            .map(|(i, &h)| (h, i))
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let k = config.k_wta.max(1);
        class_assemblies[class] = ranked
            .into_iter()
            .take(k)
            .filter(|(hits, _)| *hits > 0)
            .map(|(_, i)| (n_in + i) as CellId)
            .collect();

        let probe = stream.probe_class(class as u32);
        acc_after_learn[class] = eval_local(
            &mut eng,
            &mut learner,
            consolidator.as_mut(),
            &mut trace_ring,
            &mut area,
            &enc,
            &probe,
            n_in,
            readout0,
            n_classes,
            &mut t_cursor,
        );

        for (earlier, &initial) in acc_after_learn.iter().enumerate().take(class) {
            let p = stream.probe_class(earlier as u32);
            let after = eval_local(
                &mut eng,
                &mut learner,
                consolidator.as_mut(),
                &mut trace_ring,
                &mut area,
                &enc,
                &p,
                n_in,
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

    let mut final_acc = 0.0f32;
    for c in 0..n_classes {
        let p = stream.probe_class(c as u32);
        final_acc += eval_local(
            &mut eng,
            &mut learner,
            consolidator.as_mut(),
            &mut trace_ring,
            &mut area,
            &enc,
            &p,
            n_in,
            readout0,
            n_classes,
            &mut t_cursor,
        );
    }
    final_acc /= n_classes.max(1) as f32;

    let mut overlaps = Vec::new();
    for i in 0..n_classes {
        for j in (i + 1)..n_classes {
            if !class_assemblies[i].is_empty() && !class_assemblies[j].is_empty() {
                overlaps.push(Metrics::overlap(&class_assemblies[i], &class_assemblies[j]));
            }
        }
    }

    ContinualOutcome {
        mean_forgetting: mean_f32(forgettings.into_iter()),
        mean_overlap: mean_f32(overlaps.into_iter()),
        final_accuracy: final_acc,
        n_params: nnz,
        wake_activity_sparsity: if wake_cycles > 0 {
            wake_sparsity_sum / wake_cycles as f32
        } else {
            0.0
        },
        sleep_activity_sparsity: if sleep_cycles > 0 {
            sleep_sparsity_sum / sleep_cycles as f32
        } else {
            0.0
        },
        min_active_plastic_fraction,
        trace_buffer_bytes: trace_ring.peak_bytes,
    }
}

fn reserved_set(
    intervention: OverlapIntervention,
    assemblies: &[Vec<CellId>],
    current_class: usize,
    n_in: usize,
    n_hidden: usize,
    k: usize,
    rng: &mut Rng,
) -> Option<ReservedPolicy> {
    if current_class == 0 || intervention == OverlapIntervention::None {
        return None;
    }
    let mut prior: BTreeSet<CellId> = BTreeSet::new();
    for a in assemblies.iter().take(current_class) {
        for &c in a {
            prior.insert(c);
        }
    }
    if prior.is_empty() {
        return None;
    }
    let k = k.max(1).min(n_hidden);
    match intervention {
        OverlapIntervention::None => None,
        OverlapIntervention::ForceHigh => {
            Some(ReservedPolicy::Prefer(prior.into_iter().take(k).collect()))
        }
        OverlapIntervention::ForceLow => Some(ReservedPolicy::Exclude(prior.into_iter().collect())),
        OverlapIntervention::ShuffleOverlap => {
            // Hold activity cardinality fixed: pick a random k-set of same size
            // as the natural prior union (capped at k).
            let card = prior.len().min(k).max(1);
            let mut pool: Vec<CellId> = (0..n_hidden).map(|i| (n_in + i) as CellId).collect();
            // Fisher–Yates with BINN RNG.
            for i in (1..pool.len()).rev() {
                let j = rng.gen_index(i + 1);
                pool.swap(i, j);
            }
            Some(ReservedPolicy::Prefer(
                pool.into_iter().take(card).collect(),
            ))
        }
    }
}

#[derive(Clone, Debug)]
enum ReservedPolicy {
    Prefer(Vec<CellId>),
    Exclude(Vec<CellId>),
}

#[allow(clippy::too_many_arguments)]
fn eval_local(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    mut consolidator: Option<&mut SpikingSleepConsolidator>,
    trace_ring: &mut TraceRingBuffer,
    area: &mut Area,
    enc: &LatencyEncoder,
    probe: &[ClassIncExample],
    n_in: usize,
    readout0: CellId,
    n_classes: usize,
    t_cursor: &mut Tick,
) -> f32 {
    if probe.is_empty() {
        return 0.0;
    }
    let mut ok = 0usize;
    for ex in probe {
        let (_active, correct) = if let Some(cons) = consolidator.as_deref_mut() {
            run_multiclass_trial_consolidated(
                eng,
                learner,
                cons,
                trace_ring,
                area,
                enc,
                &ex.sequence,
                ex.label,
                n_in,
                readout0,
                n_classes,
                *t_cursor,
                false,
                None,
            )
        } else {
            run_multiclass_trial(
                eng,
                learner,
                area,
                enc,
                &ex.sequence,
                ex.label,
                readout0,
                n_classes,
                *t_cursor,
                false,
                None,
            )
        };
        if correct {
            ok += 1;
        }
        *t_cursor = eng.time() + 20;
    }
    ok as f32 / probe.len() as f32
}

#[allow(clippy::too_many_arguments)]
fn run_multiclass_trial_consolidated(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    consolidator: &mut SpikingSleepConsolidator,
    trace_ring: &mut TraceRingBuffer,
    area: &mut Area,
    enc: &LatencyEncoder,
    seq: &[Sample],
    label: u32,
    n_in: usize,
    readout0: CellId,
    n_classes: usize,
    t0: Tick,
    train: bool,
    reserved: Option<&ReservedPolicy>,
) -> (Vec<CellId>, bool) {
    let frame_stride = enc.max_delay().saturating_add(1);
    let hidden_cells: Vec<CellId> = area.cells.clone().collect();
    let hidden_end = n_in + hidden_cells.len();
    let n_cells = eng.num_cells();

    // Live Engine cell thresholds synchronized from HomeostaticRenewal (Req 3).
    let saved_thresholds: Vec<f32> = hidden_cells
        .iter()
        .map(|&cell| eng.cell(cell).theta)
        .collect();

    let excluded_set: BTreeSet<CellId> = match reserved {
        Some(ReservedPolicy::Exclude(excl)) => excl.iter().copied().collect(),
        _ => BTreeSet::new(),
    };
    for &cell in &hidden_cells {
        let c = eng.cell_mut(cell);
        c.v = 0.0;
        c.v_dend = [0.0; 4];
        // Hold somatic firing under lateral inhibition until k-WTA selects the first-crossing wave.
        c.theta = f32::INFINITY;
    }

    let mut latest_input_at = t0;
    let mut earliest_input_at = Tick::MAX;
    for (frame_i, sample) in seq.iter().enumerate() {
        let encoded = enc.encode(sample);
        for ev in &encoded {
            let at = t0
                + (frame_i as Tick)
                    .saturating_mul(frame_stride)
                    .saturating_add(ev.t);
            latest_input_at = latest_input_at.max(at);
            earliest_input_at = earliest_input_at.min(at);
            eng.force_spike(ev.cell, at);
        }
    }

    // Step tick-by-tick from the earliest input spike until the first hidden wave crosses
    // its live Engine HomeostaticRenewal threshold (first-spike latency k-WTA).
    let selection_until = latest_input_at
        .checked_add(eng.max_synaptic_delay().max(1))
        .expect("selection window overflow");
    let start_tick = if earliest_input_at == Tick::MAX {
        t0
    } else {
        earliest_input_at
    };
    let mut fired_wave: Vec<(CellId, f32)> = Vec::new();
    let mut wave_tick = selection_until;
    for t in start_tick..=selection_until {
        let _ = eng.step_until(t);
        for (&cell, &theta) in hidden_cells.iter().zip(saved_thresholds.iter()) {
            if excluded_set.contains(&cell) {
                continue;
            }
            eng.cell_mut(cell).advance_to(t);
            let v = eng.cell(cell).v;
            if v.is_finite() && v >= theta {
                fired_wave.push((cell, v - theta));
            }
        }
        if !fired_wave.is_empty() {
            wave_tick = t;
            break;
        }
    }

    let mut scores: Vec<(CellId, f32)> = if !fired_wave.is_empty() {
        let mut s = fired_wave;
        // Under ForceHigh intervention, include preferred prior-assembly cells so the
        // causal overlap intervention can bias k-WTA toward prior assemblies.
        if let Some(ReservedPolicy::Prefer(pref)) = reserved {
            for &cell in pref {
                if area.contains(cell) && !s.iter().any(|&(c, _)| c == cell) {
                    s.push((cell, -1.0));
                }
            }
        }
        s
    } else {
        hidden_cells
            .iter()
            .zip(saved_thresholds.iter())
            .filter(|(&cell, _)| !excluded_set.contains(&cell))
            .map(|(&cell, &theta)| {
                eng.cell_mut(cell).advance_to(wave_tick);
                (cell, eng.cell(cell).v, theta)
            })
            .filter(|(_, v, _)| v.is_finite() && *v > 0.0)
            .map(|(cell, v, theta)| (cell, v - theta))
            .collect()
    };

    // Mechanistic overlap intervention: bias scores before k-WTA.
    if let Some(policy) = reserved {
        match policy {
            ReservedPolicy::Prefer(pref) => {
                let set: BTreeSet<_> = pref.iter().copied().collect();
                for (cell, v) in &mut scores {
                    if set.contains(cell) {
                        *v += 10.0;
                    }
                }
            }
            ReservedPolicy::Exclude(excl) => {
                let set: BTreeSet<_> = excl.iter().copied().collect();
                scores.retain(|(cell, _)| !set.contains(cell));
            }
        }
    }

    let active_cells = k_wta(&scores, area.effective_k());
    let active = active_cells.len();
    area.log_activity(active);

    for &cell in &hidden_cells {
        let c = eng.cell_mut(cell);
        c.theta = f32::INFINITY;
        c.v = 0.0;
        c.v_dend = [0.0; 4];
    }
    // Drain remaining input events before emitting the winning assembly spike.
    if wave_tick < selection_until {
        let _ = eng.step_until(selection_until);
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
        eng.force_spike(selected, action_at);
        let until_sel = action_at
            .checked_add(delay)
            .expect("selected horizon overflow");
        let _ = eng.step_until(until_sel);

        if correct {
            let mut credit = PostSynapticCredit::zeros(n_cells);
            credit.set(selected, 1.0);
            for &h in &active_cells {
                credit.set(h, 0.5);
            }
            let trace = consolidator.capture_wake_episode(eng, learner, &credit);
            trace_ring.push(trace);
            clear_eligibility(eng);
        } else {
            let mut credit_wrong = PostSynapticCredit::zeros(n_cells);
            credit_wrong.set(selected, -1.0);
            let _ = consolidator.capture_wake_episode(eng, learner, &credit_wrong);
            // Req 5: preserve afferent (input -> hidden) eligibility across target update.
            clear_non_afferent_eligibility(eng, n_in, hidden_end);

            if target != selected {
                let target_at = until_sel
                    .checked_add(2)
                    .expect("target action time overflow");
                eng.force_spike(target, target_at);
                let until_tgt = target_at
                    .checked_add(delay)
                    .expect("target horizon overflow");
                let _ = eng.step_until(until_tgt);

                let mut credit_tgt = PostSynapticCredit::zeros(n_cells);
                credit_tgt.set(target, 1.0);
                for &h in &active_cells {
                    credit_tgt.set(h, 0.5);
                }
                let trace = consolidator.capture_wake_episode(eng, learner, &credit_tgt);
                trace_ring.push(trace);
            }
            clear_eligibility(eng);
        }
    } else {
        eng.force_spike(selected, action_at);
        let until = action_at
            .checked_add(delay)
            .expect("trial horizon overflow");
        let _ = eng.step_until(until);
    }

    // Restore synchronized HomeostaticRenewal thresholds (updated on train, preserved on eval).
    if train {
        consolidator.sync_thresholds_to_engine(eng);
        for &cell in &hidden_cells {
            eng.cell_mut(cell).v = 0.0;
        }
    } else {
        for (&cell, &theta) in hidden_cells.iter().zip(saved_thresholds.iter()) {
            let hidden = eng.cell_mut(cell);
            hidden.theta = theta;
            hidden.v = 0.0;
        }
    }
    eng.close_inhibited_cycle();

    (active_cells, pred == label)
}

#[allow(clippy::too_many_arguments)]
fn run_multiclass_trial(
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
    reserved: Option<&ReservedPolicy>,
) -> (Vec<CellId>, bool) {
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

    let mut scores: Vec<(CellId, f32)> = hidden_cells
        .iter()
        .map(|&cell| {
            eng.cell_mut(cell).advance_to(selection_until);
            (cell, eng.cell(cell).v)
        })
        .filter(|(_, v)| v.is_finite() && *v > 0.0)
        .collect();

    // Mechanistic overlap intervention: bias scores before k-WTA.
    if let Some(policy) = reserved {
        match policy {
            ReservedPolicy::Prefer(pref) => {
                let set: BTreeSet<_> = pref.iter().copied().collect();
                for (cell, v) in &mut scores {
                    if set.contains(cell) {
                        *v += 10.0;
                    }
                }
            }
            ReservedPolicy::Exclude(excl) => {
                let set: BTreeSet<_> = excl.iter().copied().collect();
                scores.retain(|(cell, _)| !set.contains(cell));
            }
        }
    }

    let active_cells = k_wta(&scores, area.effective_k());
    let active = active_cells.len();
    area.log_activity(active);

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

    (active_cells, pred == label)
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

fn build_multiclass_sparse(
    config: &C2Config,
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
    use binn_data::ClassIncConfig;

    #[test]
    fn c2_quick_pilot_runs_with_override() {
        let mut cfg = C2Config::c2_quick();
        cfg.kill_gate_override = true;
        // Shrink further for unit-test wall time.
        cfg.stream = ClassIncConfig {
            seed: 1,
            n_classes: 3,
            n_features: 3,
            train_per_class: 8,
            test_per_class: 4,
            sequence_len: 2,
            difficulty: 0.02,
        };
        cfg.n_seeds = 1;
        cfg.n_hidden = 16;
        cfg.k_wta = 1;
        cfg.baseline_replay_capacity = 8;
        let mut runner = C2Runner::new();
        let report = runner.run_c2(&cfg);
        assert_eq!(report.verdict, GateG3Verdict::Pilot);
        assert!(report.kill_gate_override);
        assert!(report.config_hash.starts_with("c2-"));
        assert_eq!(report.seeds.len(), 1);
        let s = &report.seeds[0];
        assert!(s.mean_forgetting_local.is_finite());
        assert!(s.mean_forgetting_baseline.is_finite());
    }

    #[test]
    #[should_panic(expected = "kill_gate_override")]
    fn c2_refuses_without_override() {
        let cfg = C2Config::c2_quick();
        let mut runner = C2Runner::new();
        let _ = runner.run_c2(&cfg);
    }

    #[test]
    fn intervention_direction_smoke() {
        // Mechanistic prediction: force-high forgetting ≥ force-low on a tiny schedule.
        let mut cfg = C2Config::c2_quick();
        cfg.kill_gate_override = true;
        cfg.stream = ClassIncConfig {
            seed: 2,
            n_classes: 3,
            n_features: 3,
            train_per_class: 10,
            test_per_class: 5,
            sequence_len: 2,
            difficulty: 0.02,
        };
        cfg.n_seeds = 2;
        cfg.n_hidden = 16;
        cfg.k_wta = 1;
        cfg.baseline_replay_capacity = 8;
        let mut runner = C2Runner::new();
        let report = runner.run_c2(&cfg);
        assert!(
            report.mean_forgetting_high + 1e-6 >= report.mean_forgetting_low,
            "high={:.4} low={:.4}",
            report.mean_forgetting_high,
            report.mean_forgetting_low
        );
    }

    #[test]
    fn intervention_enum_labels_are_stable() {
        assert_eq!(OverlapIntervention::ForceHigh.as_str(), "force-high");
        assert_eq!(OverlapIntervention::ForceLow.as_str(), "force-low");
        assert_eq!(
            OverlapIntervention::ShuffleOverlap.as_str(),
            "shuffle-overlap"
        );
    }

    #[test]
    fn c2_default_parity_matches_archived_c2_g3_metrics() {
        let mut cfg = C2Config::c2_default();
        assert_eq!(cfg.hash_string(), "c2-c45f08841f2f9df9");
        cfg.kill_gate_override = true;
        // Verify exact reproduction of archived seed 0 (11400787387090631700) in results/c2_g3.md.
        let s0 = run_c2_seed(&cfg, cfg.seeds()[0]);
        assert_eq!(s0.seed, 11400787387090631700);
        assert!((s0.mean_forgetting_local - 0.9106).abs() < 1e-3);
        assert!((s0.mean_forgetting_baseline - 0.2725).abs() < 1e-3);
        assert!((s0.forgetting_force_high - 1.0000).abs() < 1e-3);
        assert!((s0.forgetting_force_low - 0.0000).abs() < 1e-3);
        assert!((s0.forgetting_shuffle - 0.5474).abs() < 1e-3);
        assert!((s0.final_accuracy_local - 0.2050).abs() < 1e-3);
        assert!((s0.final_accuracy_baseline - 0.6650).abs() < 1e-3);
    }

    #[test]
    fn sleep_consolidation_is_zero_ulp_deterministic_and_obeys_budget_and_gc7() {
        let mut cfg = C2Config::c2_sleep_consolidation_quick();
        cfg.kill_gate_override = true;
        let seed = cfg.seeds()[0];

        let run_a = run_c2_seed(&cfg, seed);
        let run_b = run_c2_seed(&cfg, seed);

        // 0-ULP bit-identical determinism (GC3).
        assert_eq!(
            run_a.mean_forgetting_local.to_bits(),
            run_b.mean_forgetting_local.to_bits()
        );
        assert_eq!(
            run_a.final_accuracy_local.to_bits(),
            run_b.final_accuracy_local.to_bits()
        );
        assert_eq!(
            run_a.forgetting_force_high.to_bits(),
            run_b.forgetting_force_high.to_bits()
        );
        assert_eq!(
            run_a.forgetting_force_low.to_bits(),
            run_b.forgetting_force_low.to_bits()
        );
        assert_eq!(
            run_a.forgetting_shuffle.to_bits(),
            run_b.forgetting_shuffle.to_bits()
        );
        assert_eq!(
            run_a.wake_activity_sparsity.to_bits(),
            run_b.wake_activity_sparsity.to_bits()
        );
        assert_eq!(
            run_a.sleep_activity_sparsity.to_bits(),
            run_b.sleep_activity_sparsity.to_bits()
        );
        assert_eq!(
            run_a.min_active_plastic_fraction.to_bits(),
            run_b.min_active_plastic_fraction.to_bits()
        );
        assert_eq!(run_a.trace_buffer_bytes, run_b.trace_buffer_bytes);

        // GC7 wake & sleep sparsity bounded by k / N, and active plastic fraction > 0.90.
        let cap = cfg.nominal_activity_fraction() + 1e-6;
        assert!(run_a.wake_activity_sparsity > 0.0 && run_a.wake_activity_sparsity <= cap);
        assert!(run_a.sleep_activity_sparsity > 0.0 && run_a.sleep_activity_sparsity <= cap);
        assert!(
            run_a.min_active_plastic_fraction > 0.90,
            "min_active_plastic_fraction={}",
            run_a.min_active_plastic_fraction
        );
        // Budget parity: compressed trace ring buffer stays strictly below replay baseline bytes.
        assert!(
            run_a.trace_buffer_bytes > 0 && run_a.trace_buffer_bytes < run_a.baseline_replay_bytes,
            "trace_bytes={} baseline_bytes={}",
            run_a.trace_buffer_bytes,
            run_a.baseline_replay_bytes
        );
    }
}
