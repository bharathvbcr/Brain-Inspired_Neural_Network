//! Multi-dataset Split-SHD and Split-N-MNIST continual learning campaign orchestrator.
//!
//! Runs the production local spiking path (`Engine` + `Area` + `ThreeFactor`)
//! alongside parameter-matched pure-Rust continual backprop baselines
//! (EWC, SI, MAS, Algorithm-R reservoir ER, and DER++) across synthetic,
//! auditory Split-SHD, and visual Split-N-MNIST streams.
//!
//! Enforces:
//! - Kill-gate override (`--enable-c2` / `--override-g2-for c2`)
//! - GC3 bit-exact reproducibility per seed (zero wall-clock fields in outputs)
//! - GC7 mandatory `activity_sparsity` in every JSONL record and markdown row
//! - Automatic parameter-count parity checks (`n_params_local` vs `n_params_baseline`)

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use binn_areas::{k_wta, wire, Area, AreaRole, Pos, WiringPrior};
use binn_core::{Csr, Rng, Tick};
use binn_data::{
    sha256_hex, ClassIncConfig, ContinualExample, ContinualTrack, Encoder, LatencyEncoder, Metrics,
    NeuromorphicContinualBenchmark,
};
use binn_engine::{CellId, Engine};
use binn_learn::{
    ContinualDerPpBaseline, ContinualErBaseline, ContinualEwcBaseline, ContinualLifConfig,
    ContinualLifNet, ContinualMasBaseline, ContinualSiBaseline, MatchedForward, Modulators,
    ThreeFactor, DEFAULT_MATCHED_BETA,
};

use crate::c2_config::C2Config;
use crate::logging::json_escape;
use crate::runner::clear_eligibility;

/// Protocol version mixed into continual-campaign config hashes.
pub const CONTINUAL_CAMPAIGN_PROTOCOL_VERSION: u64 = 1;
/// Prefix for continual-campaign config hashes.
pub const CONTINUAL_CAMPAIGN_HASH_PREFIX: &str = "c2camp-";

/// Configuration for a cross-modal continual learning campaign.
#[derive(Clone, Debug)]
pub struct ContinualCampaignConfig {
    pub c2: C2Config,
    pub tracks: Vec<ContinualTrack>,
    pub shd_dir: Option<PathBuf>,
    pub nmnist_dir: Option<PathBuf>,
    pub baseline_forward: MatchedForward,
    pub baseline_lr: f32,
    pub ewc_lambda: f32,
    pub si_c: f32,
    pub si_xi: f32,
    pub mas_lambda: f32,
    pub der_alpha: f32,
    pub der_beta: f32,
    pub replay_capacity: usize,
    pub replay_batch: usize,
}

impl ContinualCampaignConfig {
    pub fn quick(tracks: Vec<ContinualTrack>) -> Self {
        let mut c2 = C2Config::c2_quick();
        c2.n_seeds = 2;
        c2.n_hidden = 24;
        c2.k_wta = 2;
        Self {
            c2,
            tracks,
            shd_dir: None,
            nmnist_dir: None,
            baseline_forward: MatchedForward::Recurrent,
            baseline_lr: 0.04,
            ewc_lambda: 10.0,
            si_c: 1.0,
            si_xi: 0.1,
            mas_lambda: 1.0,
            der_alpha: 0.5,
            der_beta: 0.5,
            replay_capacity: 32,
            replay_batch: 4,
        }
    }

    pub fn scientific(tracks: Vec<ContinualTrack>) -> Self {
        let c2 = C2Config::c2_default();
        Self {
            c2,
            tracks,
            shd_dir: None,
            nmnist_dir: None,
            baseline_forward: MatchedForward::Recurrent,
            baseline_lr: 0.03,
            ewc_lambda: 15.0,
            si_c: 1.0,
            si_xi: 0.1,
            mas_lambda: 1.0,
            der_alpha: 0.5,
            der_beta: 0.5,
            replay_capacity: 200,
            replay_batch: 8,
        }
    }

    /// Stable FNV-1a 64-bit hash extending `C2Config::hash()` lineage.
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, CONTINUAL_CAMPAIGN_PROTOCOL_VERSION);
        mix(&mut h, self.c2.hash());
        mix(&mut h, self.tracks.len() as u64);
        for &t in &self.tracks {
            for &b in t.as_str().as_bytes() {
                mix(&mut h, b as u64);
            }
        }
        mix(&mut h, u64::from(self.baseline_forward.is_recurrent()));
        mix(&mut h, self.baseline_lr.to_bits() as u64);
        mix(&mut h, self.ewc_lambda.to_bits() as u64);
        mix(&mut h, self.si_c.to_bits() as u64);
        mix(&mut h, self.si_xi.to_bits() as u64);
        mix(&mut h, self.mas_lambda.to_bits() as u64);
        mix(&mut h, self.der_alpha.to_bits() as u64);
        mix(&mut h, self.der_beta.to_bits() as u64);
        mix(&mut h, self.replay_capacity as u64);
        mix(&mut h, self.replay_batch as u64);
        h
    }

    pub fn hash_string(&self) -> String {
        format!("{}{:016x}", CONTINUAL_CAMPAIGN_HASH_PREFIX, self.hash())
    }
}

/// One deterministic JSONL cell provenance record.
#[derive(Clone, Debug, PartialEq)]
pub struct CampaignCellRecord {
    pub binary_hash: String,
    pub config_hash: String,
    pub c2_config_hash: String,
    pub track: String,
    pub modality: String,
    pub method: String,
    pub seed: u64,
    pub n_params: usize,
    pub n_params_local: usize,
    pub n_params_baseline: usize,
    pub param_parity_ratio: f32,
    pub memory_bytes: usize,
    pub activity_sparsity: f32,
    pub a_t: f32,
    pub f_t: f32,
    pub dataset_cache_hash: String,
    pub fixture: bool,
}

impl CampaignCellRecord {
    /// Serialize as one deterministic stdlib JSONL object (GC7 includes `activity_sparsity`).
    pub fn to_jsonl_line(&self) -> String {
        format!(
            "{{\"binary_hash\":\"{}\",\"config_hash\":\"{}\",\"c2_config_hash\":\"{}\",\
             \"track\":\"{}\",\"modality\":\"{}\",\"method\":\"{}\",\"seed\":{},\
             \"n_params\":{},\"n_params_local\":{},\"n_params_baseline\":{},\
             \"param_parity_ratio\":{:.6},\"memory_bytes\":{},\"activity_sparsity\":{:.6},\
             \"A_T\":{:.6},\"F_T\":{:.6},\"dataset_cache_hash\":\"{}\",\"fixture\":{}}}",
            json_escape(&self.binary_hash),
            json_escape(&self.config_hash),
            json_escape(&self.c2_config_hash),
            json_escape(&self.track),
            json_escape(&self.modality),
            json_escape(&self.method),
            self.seed,
            self.n_params,
            self.n_params_local,
            self.n_params_baseline,
            self.param_parity_ratio,
            self.memory_bytes,
            self.activity_sparsity,
            self.a_t,
            self.f_t,
            json_escape(&self.dataset_cache_hash),
            self.fixture
        )
    }
}

/// Aggregated cross-modal continual campaign report.
#[derive(Clone, Debug)]
pub struct ContinualCampaignReport {
    pub binary_hash: String,
    pub config_hash: String,
    pub c2_config_hash: String,
    pub cells: Vec<CampaignCellRecord>,
}

impl ContinualCampaignReport {
    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for cell in &self.cells {
            out.push_str(&cell.to_jsonl_line());
            out.push('\n');
        }
        out
    }
}

/// Compute SHA-256 of the running executable for provenance logging.
pub fn current_binary_sha256() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .map(|bytes| sha256_hex(&bytes))
        .unwrap_or_else(|| sha256_hex(b"binn-continual-campaign-unknown-exe"))
}

/// Execute the continual campaign across all configured tracks and seeds.
pub fn run_continual_campaign(cfg: &ContinualCampaignConfig) -> ContinualCampaignReport {
    assert!(
        cfg.c2.kill_gate_override,
        "continual_campaign requires kill_gate_override (--enable-c2 / --override-g2-for c2)"
    );
    let binary_hash = current_binary_sha256();
    let config_hash = cfg.hash_string();
    let c2_config_hash = cfg.c2.hash_string();
    let mut cells = Vec::new();

    for &track in &cfg.tracks {
        let cache_dir = match track {
            ContinualTrack::Synthetic => None,
            ContinualTrack::SplitShd => cfg.shd_dir.as_deref(),
            ContinualTrack::SplitNmnist => cfg.nmnist_dir.as_deref(),
        };
        for seed in cfg.c2.seeds() {
            let synth_cfg = make_synthetic_cfg(&cfg.c2, seed);
            let bm_probe = NeuromorphicContinualBenchmark::open(
                track,
                Some(synth_cfg.clone()),
                cache_dir,
                seed,
            );
            let dataset_cache_hash = bm_probe.dataset_cache_hash().to_string();
            let fixture = bm_probe.is_fixture();
            let n_in = bm_probe.n_in();
            let n_classes = bm_probe.n_classes();

            // 1. Local spiking BINN path (production Engine + Area + ThreeFactor).
            let local_out = run_local_track(
                &cfg.c2,
                NeuromorphicContinualBenchmark::open(
                    track,
                    Some(synth_cfg.clone()),
                    cache_dir,
                    seed,
                ),
                seed,
            );
            let n_params_local = local_out.n_params;

            // 2. Automatic parameter-count parity matching for surrogate-LIF baselines.
            let matched_hidden = ContinualLifNet::matched_hidden_for_params(
                n_in,
                n_classes,
                cfg.baseline_forward,
                n_params_local,
            );
            let n_params_baseline =
                ContinualLifNet::param_count(n_in, matched_hidden, n_classes, cfg.baseline_forward);
            let parity_ratio = n_params_baseline as f32 / n_params_local.max(1) as f32;

            cells.push(CampaignCellRecord {
                binary_hash: binary_hash.clone(),
                config_hash: config_hash.clone(),
                c2_config_hash: c2_config_hash.clone(),
                track: track.as_str().to_string(),
                modality: track.modality().as_str().to_string(),
                method: "binn-local".to_string(),
                seed,
                n_params: n_params_local,
                n_params_local,
                n_params_baseline,
                param_parity_ratio: parity_ratio,
                memory_bytes: local_out.memory_bytes,
                activity_sparsity: local_out.activity_sparsity,
                a_t: local_out.a_t,
                f_t: local_out.f_t,
                dataset_cache_hash: dataset_cache_hash.clone(),
                fixture,
            });

            let lif_cfg = ContinualLifConfig {
                n_in,
                n_hidden: matched_hidden,
                n_classes,
                forward: cfg.baseline_forward,
                beta: DEFAULT_MATCHED_BETA,
                lr: cfg.baseline_lr,
                seed,
            };

            // 3. EWC, SI, MAS, ER, DER++ parameter-matched baselines.
            let baseline_runs = [
                (
                    "ewc",
                    run_ewc_track(
                        lif_cfg,
                        cfg.ewc_lambda,
                        NeuromorphicContinualBenchmark::open(
                            track,
                            Some(synth_cfg.clone()),
                            cache_dir,
                            seed,
                        ),
                    ),
                ),
                (
                    "si",
                    run_si_track(
                        lif_cfg,
                        cfg.si_c,
                        cfg.si_xi,
                        NeuromorphicContinualBenchmark::open(
                            track,
                            Some(synth_cfg.clone()),
                            cache_dir,
                            seed,
                        ),
                    ),
                ),
                (
                    "mas",
                    run_mas_track(
                        lif_cfg,
                        cfg.mas_lambda,
                        NeuromorphicContinualBenchmark::open(
                            track,
                            Some(synth_cfg.clone()),
                            cache_dir,
                            seed,
                        ),
                    ),
                ),
                (
                    "er",
                    run_er_track(
                        lif_cfg,
                        cfg.replay_capacity,
                        cfg.replay_batch,
                        None,
                        NeuromorphicContinualBenchmark::open(
                            track,
                            Some(synth_cfg.clone()),
                            cache_dir,
                            seed,
                        ),
                    ),
                ),
                (
                    "derpp",
                    run_er_track(
                        lif_cfg,
                        cfg.replay_capacity,
                        cfg.replay_batch,
                        Some((cfg.der_alpha, cfg.der_beta)),
                        NeuromorphicContinualBenchmark::open(
                            track,
                            Some(synth_cfg),
                            cache_dir,
                            seed,
                        ),
                    ),
                ),
            ];

            for (method, out) in baseline_runs {
                cells.push(CampaignCellRecord {
                    binary_hash: binary_hash.clone(),
                    config_hash: config_hash.clone(),
                    c2_config_hash: c2_config_hash.clone(),
                    track: track.as_str().to_string(),
                    modality: track.modality().as_str().to_string(),
                    method: method.to_string(),
                    seed,
                    n_params: out.n_params,
                    n_params_local,
                    n_params_baseline: out.n_params,
                    param_parity_ratio: out.n_params as f32 / n_params_local.max(1) as f32,
                    memory_bytes: out.memory_bytes,
                    activity_sparsity: out.activity_sparsity,
                    a_t: out.a_t,
                    f_t: out.f_t,
                    dataset_cache_hash: dataset_cache_hash.clone(),
                    fixture,
                });
            }
        }
    }

    ContinualCampaignReport {
        binary_hash,
        config_hash,
        c2_config_hash,
        cells,
    }
}

/// Render a deterministic cross-modal markdown summary report.
pub fn render_campaign_markdown(
    report: &ContinualCampaignReport,
    cfg: &ContinualCampaignConfig,
) -> String {
    let mut md = String::new();
    md.push_str("# Multi-Modal Continual Learning Campaign (Split-SHD & Split-N-MNIST)\n\n");
    md.push_str(
        "**Kill-gate override:** exploratory post-G2 branch (`--enable-c2`). \
         Gate G2 FAIL under `c1-118207fbc3eaba53` still stands.\n\n",
    );
    let _ = writeln!(&mut md, "- binary_hash: `{}`", report.binary_hash);
    let _ = writeln!(&mut md, "- config_hash: `{}`", report.config_hash);
    let _ = writeln!(&mut md, "- c2_config_hash: `{}`", report.c2_config_hash);
    let _ = writeln!(&mut md, "- quick/PILOT: {}", cfg.c2.quick);
    let _ = writeln!(&mut md, "- seeds: {}", cfg.c2.n_seeds);
    let _ = writeln!(
        &mut md,
        "- baseline_forward: `{}` (replay_capacity={}, replay_batch={})\n",
        cfg.baseline_forward.label(),
        cfg.replay_capacity,
        cfg.replay_batch
    );

    md.push_str("## Cross-Modal Summary (mean across seeds)\n\n");
    md.push_str(
        "| track | modality | method | n_params_local | n_params_baseline | parity | memory_bytes | activity_sparsity | A_T | F_T | dataset_cache_hash |\n",
    );
    md.push_str("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n");

    let mut groups: BTreeMap<(String, String, String), Vec<&CampaignCellRecord>> = BTreeMap::new();
    for cell in &report.cells {
        groups
            .entry((
                cell.track.clone(),
                cell.modality.clone(),
                cell.method.clone(),
            ))
            .or_default()
            .push(cell);
    }
    for ((track, modality, method), rows) in &groups {
        let n = rows.len().max(1) as f32;
        let a_t = rows.iter().map(|r| r.a_t).sum::<f32>() / n;
        let f_t = rows.iter().map(|r| r.f_t).sum::<f32>() / n;
        let sp = rows.iter().map(|r| r.activity_sparsity).sum::<f32>() / n;
        let mem = rows.iter().map(|r| r.memory_bytes).sum::<usize>() / rows.len().max(1);
        let first = rows[0];
        let short_hash = &first.dataset_cache_hash[..first.dataset_cache_hash.len().min(16)];
        let _ = writeln!(
            &mut md,
            "| {} | {} | {} | {} | {} | {:.3} | {} | {:.4} | {:.4} | {:.4} | `{}` |",
            track,
            modality,
            method,
            first.n_params_local,
            first.n_params_baseline,
            first.param_parity_ratio,
            mem,
            sp,
            a_t,
            f_t,
            short_hash
        );
    }

    md.push_str("\n## Per-Cell Provenance\n\n");
    md.push_str(
        "| track | method | seed | n_params_local | n_params_baseline | memory_bytes | activity_sparsity | A_T | F_T | dataset_cache_hash |\n",
    );
    md.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for c in &report.cells {
        let short_hash = &c.dataset_cache_hash[..c.dataset_cache_hash.len().min(16)];
        let _ = writeln!(
            &mut md,
            "| {} | {} | {} | {} | {} | {} | {:.4} | {:.4} | {:.4} | `{}` |",
            c.track,
            c.method,
            c.seed,
            c.n_params_local,
            c.n_params_baseline,
            c.memory_bytes,
            c.activity_sparsity,
            c.a_t,
            c.f_t,
            short_hash
        );
    }
    md
}

struct TrackOutcome {
    a_t: f32,
    f_t: f32,
    n_params: usize,
    memory_bytes: usize,
    activity_sparsity: f32,
}

fn make_synthetic_cfg(c2: &C2Config, seed: u64) -> ClassIncConfig {
    let mut cfg = c2.stream.clone();
    cfg.seed ^= seed;
    cfg
}

fn to_probe_tuples(examples: &[ContinualExample]) -> Vec<(&[f32], usize, u32)> {
    examples
        .iter()
        .map(|e| (e.frames.as_slice(), e.t, e.label))
        .collect()
}

fn finalize_cl_metrics(acc_after_learn: &[f32], final_accs: &[f32]) -> (f32, f32) {
    let n = final_accs.len().max(1);
    let a_t = final_accs.iter().sum::<f32>() / n as f32;
    let mut forgettings = Vec::new();
    for i in 0..acc_after_learn.len().saturating_sub(1) {
        forgettings
            .push(Metrics::forgetting(acc_after_learn[i] as f64, final_accs[i] as f64) as f32);
    }
    let f_t = if forgettings.is_empty() {
        0.0
    } else {
        forgettings.iter().sum::<f32>() / forgettings.len() as f32
    };
    (a_t, f_t)
}

fn run_ewc_track(
    lif_cfg: ContinualLifConfig,
    ewc_lambda: f32,
    mut bm: NeuromorphicContinualBenchmark,
) -> TrackOutcome {
    let n_phases = bm.n_phases();
    let mut model = ContinualEwcBaseline::new(lif_cfg, ewc_lambda);
    let mut acc_after_learn = vec![0.0f32; n_phases];

    while !bm.exhausted() {
        let phase = bm.phase();
        let batch = bm.drain_phase_train();
        for ex in &batch {
            model.observe(&ex.frames, ex.t, ex.label);
        }
        let refs = to_probe_tuples(&batch);
        model.consolidate_task(&refs);
        let probe = bm.probe_phase(phase);
        let probe_refs = to_probe_tuples(&probe);
        acc_after_learn[phase] = model.evaluate_with_sparsity(&probe_refs).0;
        if !bm.advance_phase() {
            break;
        }
    }

    let mut final_accs = Vec::with_capacity(n_phases);
    for p in 0..n_phases {
        let probe = bm.probe_phase(p);
        let probe_refs = to_probe_tuples(&probe);
        final_accs.push(model.evaluate_with_sparsity(&probe_refs).0);
    }
    let (a_t, f_t) = finalize_cl_metrics(&acc_after_learn, &final_accs);
    TrackOutcome {
        a_t,
        f_t,
        n_params: model.n_params(),
        memory_bytes: model.memory_bytes(),
        activity_sparsity: model.mean_activity_sparsity(),
    }
}

fn run_si_track(
    lif_cfg: ContinualLifConfig,
    si_c: f32,
    si_xi: f32,
    mut bm: NeuromorphicContinualBenchmark,
) -> TrackOutcome {
    let n_phases = bm.n_phases();
    let mut model = ContinualSiBaseline::new(lif_cfg, si_c, si_xi);
    let mut acc_after_learn = vec![0.0f32; n_phases];

    while !bm.exhausted() {
        let phase = bm.phase();
        let batch = bm.drain_phase_train();
        for ex in &batch {
            model.observe(&ex.frames, ex.t, ex.label);
        }
        model.consolidate_task();
        let probe = bm.probe_phase(phase);
        let probe_refs = to_probe_tuples(&probe);
        acc_after_learn[phase] = model.evaluate_with_sparsity(&probe_refs).0;
        if !bm.advance_phase() {
            break;
        }
    }

    let mut final_accs = Vec::with_capacity(n_phases);
    for p in 0..n_phases {
        let probe = bm.probe_phase(p);
        let probe_refs = to_probe_tuples(&probe);
        final_accs.push(model.evaluate_with_sparsity(&probe_refs).0);
    }
    let (a_t, f_t) = finalize_cl_metrics(&acc_after_learn, &final_accs);
    TrackOutcome {
        a_t,
        f_t,
        n_params: model.n_params(),
        memory_bytes: model.memory_bytes(),
        activity_sparsity: model.mean_activity_sparsity(),
    }
}

fn run_mas_track(
    lif_cfg: ContinualLifConfig,
    mas_lambda: f32,
    mut bm: NeuromorphicContinualBenchmark,
) -> TrackOutcome {
    let n_phases = bm.n_phases();
    let mut model = ContinualMasBaseline::new(lif_cfg, mas_lambda);
    let mut acc_after_learn = vec![0.0f32; n_phases];

    while !bm.exhausted() {
        let phase = bm.phase();
        let batch = bm.drain_phase_train();
        for ex in &batch {
            model.observe(&ex.frames, ex.t, ex.label);
        }
        let unlabeled: Vec<(&[f32], usize)> =
            batch.iter().map(|e| (e.frames.as_slice(), e.t)).collect();
        model.consolidate_task(&unlabeled);
        let probe = bm.probe_phase(phase);
        let probe_refs = to_probe_tuples(&probe);
        acc_after_learn[phase] = model.evaluate_with_sparsity(&probe_refs).0;
        if !bm.advance_phase() {
            break;
        }
    }

    let mut final_accs = Vec::with_capacity(n_phases);
    for p in 0..n_phases {
        let probe = bm.probe_phase(p);
        let probe_refs = to_probe_tuples(&probe);
        final_accs.push(model.evaluate_with_sparsity(&probe_refs).0);
    }
    let (a_t, f_t) = finalize_cl_metrics(&acc_after_learn, &final_accs);
    TrackOutcome {
        a_t,
        f_t,
        n_params: model.n_params(),
        memory_bytes: model.memory_bytes(),
        activity_sparsity: model.mean_activity_sparsity(),
    }
}

fn run_er_track(
    lif_cfg: ContinualLifConfig,
    replay_capacity: usize,
    replay_batch: usize,
    der_weights: Option<(f32, f32)>,
    mut bm: NeuromorphicContinualBenchmark,
) -> TrackOutcome {
    let n_phases = bm.n_phases();
    let mut model = match der_weights {
        Some((alpha, beta)) => {
            ContinualDerPpBaseline::new_der_pp(lif_cfg, replay_capacity, replay_batch, alpha, beta)
        }
        None => ContinualErBaseline::new_er(lif_cfg, replay_capacity, replay_batch),
    };
    let mut acc_after_learn = vec![0.0f32; n_phases];

    while !bm.exhausted() {
        let phase = bm.phase();
        let batch = bm.drain_phase_train();
        for ex in &batch {
            model.observe(&ex.frames, ex.t, ex.label);
        }
        let probe = bm.probe_phase(phase);
        let probe_refs = to_probe_tuples(&probe);
        acc_after_learn[phase] = model.evaluate_with_sparsity(&probe_refs).0;
        if !bm.advance_phase() {
            break;
        }
    }

    let mut final_accs = Vec::with_capacity(n_phases);
    for p in 0..n_phases {
        let probe = bm.probe_phase(p);
        let probe_refs = to_probe_tuples(&probe);
        final_accs.push(model.evaluate_with_sparsity(&probe_refs).0);
    }
    let (a_t, f_t) = finalize_cl_metrics(&acc_after_learn, &final_accs);
    TrackOutcome {
        a_t,
        f_t,
        n_params: model.n_params(),
        memory_bytes: model.memory_bytes(),
        activity_sparsity: model.mean_activity_sparsity(),
    }
}

fn run_local_track(
    config: &C2Config,
    mut bm: NeuromorphicContinualBenchmark,
    seed: u64,
) -> TrackOutcome {
    let n_in = bm.n_in();
    let n_hidden = config.n_hidden;
    let n_classes = bm.n_classes();
    let n_phases = bm.n_phases();
    let readout0 = (n_in + n_hidden) as CellId;
    let n_cells = n_in + n_hidden + n_classes;

    let mut eng = Engine::with_cells(n_cells);
    let conn = build_sparse_graph(config, seed, n_in, n_hidden, n_classes);
    let nnz = conn.nnz();
    eng.set_connectivity(conn, vec![config.init_w; nnz]);

    let mut area = Area::new(n_in as CellId..(n_in + n_hidden) as CellId, config.k_wta);
    let mut learner = ThreeFactor::new(config.eta, config.lambda, config.tau_e);
    let enc = LatencyEncoder::new(n_in, (bm.t() as Tick).max(1), 0);

    let mut acc_after_learn = vec![0.0f32; n_phases];
    let mut t_cursor: Tick = 0;
    let mut sparsity_sum = 0.0f64;
    let mut sparsity_trials = 0u64;

    while !bm.exhausted() {
        let phase = bm.phase();
        let batch = bm.drain_phase_train();
        for ex in &batch {
            let (sp, _) = run_local_trial(
                &mut eng,
                &mut learner,
                &mut area,
                &enc,
                ex,
                readout0,
                n_classes,
                t_cursor,
                true,
            );
            sparsity_sum += f64::from(sp);
            sparsity_trials += 1;
            t_cursor = eng.time() + 20;
        }
        let probe = bm.probe_phase(phase);
        acc_after_learn[phase] = eval_local_probe(
            &mut eng,
            &mut learner,
            &mut area,
            &enc,
            &probe,
            readout0,
            n_classes,
            &mut t_cursor,
        );
        if !bm.advance_phase() {
            break;
        }
    }

    let mut final_accs = Vec::with_capacity(n_phases);
    for p in 0..n_phases {
        let probe = bm.probe_phase(p);
        final_accs.push(eval_local_probe(
            &mut eng,
            &mut learner,
            &mut area,
            &enc,
            &probe,
            readout0,
            n_classes,
            &mut t_cursor,
        ));
    }

    let (a_t, f_t) = finalize_cl_metrics(&acc_after_learn, &final_accs);
    let activity_sparsity = if sparsity_trials == 0 {
        0.0
    } else {
        (sparsity_sum / sparsity_trials as f64) as f32
    };
    TrackOutcome {
        a_t,
        f_t,
        n_params: nnz,
        memory_bytes: nnz * std::mem::size_of::<f32>(),
        activity_sparsity,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_local_probe(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    enc: &LatencyEncoder,
    probe: &[ContinualExample],
    readout0: CellId,
    n_classes: usize,
    t_cursor: &mut Tick,
) -> f32 {
    if probe.is_empty() {
        return 0.0;
    }
    let mut ok = 0usize;
    for ex in probe {
        let (_, correct) = run_local_trial(
            eng, learner, area, enc, ex, readout0, n_classes, *t_cursor, false,
        );
        if correct {
            ok += 1;
        }
        *t_cursor = eng.time() + 20;
    }
    ok as f32 / probe.len() as f32
}

#[allow(clippy::too_many_arguments)]
fn run_local_trial(
    eng: &mut Engine,
    learner: &mut ThreeFactor,
    area: &mut Area,
    enc: &LatencyEncoder,
    ex: &ContinualExample,
    readout0: CellId,
    n_classes: usize,
    t0: Tick,
    train: bool,
) -> (f32, bool) {
    let hidden_cells: Vec<CellId> = area.cells.clone().collect();
    let n_hidden = hidden_cells.len();
    let saved_thresholds: Vec<f32> = hidden_cells
        .iter()
        .map(|&cell| eng.cell(cell).theta)
        .collect();
    for &cell in &hidden_cells {
        eng.cell_mut(cell).theta = f32::INFINITY;
    }

    let frame_stride = enc.max_delay().saturating_add(1);
    let mut latest_input_at = t0;
    let samples = ex.to_samples();
    // Cap latency-encoded frames to 4 temporal slices for tractable event-driven simulation on long fixtures.
    let stride = (samples.len() / 4).max(1);
    for (frame_i, sample) in samples.iter().step_by(stride).enumerate() {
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

    let scores: Vec<(CellId, f32)> = hidden_cells
        .iter()
        .map(|&cell| {
            eng.cell_mut(cell).advance_to(selection_until);
            (cell, eng.cell(cell).v)
        })
        .filter(|(_, v)| v.is_finite() && *v > 0.0)
        .collect();

    let active_cells = k_wta(&scores, area.effective_k());
    let active = active_cells.len();
    area.log_activity(active);
    let sparsity = Metrics::sparsity(active, n_hidden);

    for &cell in &hidden_cells {
        eng.cell_mut(cell).v = 0.0;
    }
    let winner_at = selection_until.checked_add(1).expect("winner overflow");
    for &cell in &active_cells {
        eng.force_spike(cell, winner_at);
    }
    let readout_until = winner_at
        .checked_add(eng.max_synaptic_delay().max(1) + 4)
        .expect("readout overflow");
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
    let target = readout0 + ex.label;
    let action_at = readout_until.checked_add(1).expect("action overflow");
    let delay = eng.max_synaptic_delay().max(1) + 4;

    if train {
        let correct = pred == ex.label;
        let reward = if correct { 1.0 } else { -1.0 };
        eng.force_spike(selected, action_at);
        let until_sel = action_at.checked_add(delay).expect("sel overflow");
        let _ = eng.step_until(until_sel);
        let _ = learner.update_counted(eng, Modulators::reward(reward));
        clear_eligibility(eng);
        if !correct && target != selected {
            let target_at = until_sel.checked_add(2).expect("target overflow");
            eng.force_spike(target, target_at);
            let until_tgt = target_at.checked_add(delay).expect("tgt overflow");
            let _ = eng.step_until(until_tgt);
            let _ = learner.update_counted(eng, Modulators::reward(1.0));
            clear_eligibility(eng);
        }
    } else {
        eng.force_spike(selected, action_at);
        let until = action_at.checked_add(delay).expect("eval overflow");
        let _ = eng.step_until(until);
    }

    for (&cell, &theta) in hidden_cells.iter().zip(saved_thresholds.iter()) {
        let hidden = eng.cell_mut(cell);
        hidden.theta = theta;
        hidden.v = 0.0;
    }
    eng.close_inhibited_cycle();

    (sparsity, pred == ex.label)
}

fn build_sparse_graph(
    config: &C2Config,
    seed: u64,
    n_in: usize,
    n_hidden: usize,
    n_classes: usize,
) -> Csr {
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
            if rng.next_f32() < 0.55 && !row.contains(&ro) {
                row.push(ro);
            }
        }
    }
    for row in &mut rows {
        row.sort_unstable();
        row.dedup();
    }
    Csr::from_adjacency(&rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn campaign_quick_all_tracks_is_byte_deterministic() {
        let mut cfg = ContinualCampaignConfig::quick(vec![
            ContinualTrack::Synthetic,
            ContinualTrack::SplitShd,
            ContinualTrack::SplitNmnist,
        ]);
        cfg.c2.kill_gate_override = true;
        cfg.c2.n_seeds = 1;
        cfg.c2.n_hidden = 12;
        cfg.c2.stream.train_per_class = 6;
        cfg.c2.stream.test_per_class = 3;

        let r1 = run_continual_campaign(&cfg);
        let r2 = run_continual_campaign(&cfg);
        assert_eq!(r1.to_jsonl(), r2.to_jsonl());
        assert_eq!(
            render_campaign_markdown(&r1, &cfg),
            render_campaign_markdown(&r2, &cfg)
        );
        // 3 tracks × 1 seed × 6 methods = 18 cells
        assert_eq!(r1.cells.len(), 18);
        for line in r1.to_jsonl().lines() {
            assert!(line.contains("\"n_params_local\":"));
            assert!(line.contains("\"n_params_baseline\":"));
            assert!(line.contains("\"activity_sparsity\":"));
            assert!(line.contains("\"A_T\":"));
            assert!(line.contains("\"F_T\":"));
            assert!(line.contains("\"dataset_cache_hash\":"));
        }
    }

    #[test]
    #[should_panic(expected = "kill_gate_override")]
    fn campaign_refuses_without_kill_gate_override() {
        let cfg = ContinualCampaignConfig::quick(vec![ContinualTrack::Synthetic]);
        let _ = run_continual_campaign(&cfg);
    }
}
