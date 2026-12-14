//! U18-U20 / Gate G5 efficiency harness + P2 Engine F1/F5 systems.
//!
//! Reports deterministic partitioned-engine parity, reset-aware scan timing /
//! barrier headroom (F1), phased AC/MAC accounting with disclosed 45 nm CMOS
//! Horowitz (ISSCC 2014) modeled energy proxies alongside measured wall-clock
//! time and peak RSS, and Gate G5 evaluation on both C1 (chance-floor gated)
//! and a non-chance SHD sparse-vs-dense comparison. Does **not** reopen G2/G4.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use binn_core::Csr;
use binn_data::{
    default_shd_dir, load_shd_split_capped, synthesize_fixture, EnergyModel, EnergyProxyReport,
    Metrics, OpCounters, PhasedWorkCounters, ShdSample, ShdSplit, WorkCosts,
};
use binn_engine::{Engine, ParallelismProfile, PartitionPlan, PARALLEL_CELL_THRESHOLD};
use binn_lab::{
    peak_rss_bytes, shd_sample_to_example, ConditionLabel, Config, RunLog, Runner, StructuredLogger,
};
use binn_learn::{
    forward_scan_training, shd_matched_forward_arm_tau_counted,
    shd_matched_loss_only_and_gradient_arm_tau_with_workspace, ForwardOpCounts, MatchedArm,
    MatchedShdSample, ShdArmAdam, ShdArmWeightLayout, ShdArmWeights, ShdArmWorkspace,
    ShdMatchedWeights, ShdSuperSpikeCeiling, ShdTrainConfig, MATCHED_PHYSICAL_TAU_MS,
};

/// Preregistered Gate G5 policy enforcing a non-chance accuracy floor, a
/// Pareto accuracy-loss bar relative to the parameter-matched baseline, and
/// a modeled inference energy advantage (`ratio < max_energy_ratio < 1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct GateG5Policy {
    chance_accuracy: f64,
    min_margin: f64,
    max_accuracy_loss: f64,
    max_energy_ratio: f64,
}

impl GateG5Policy {
    /// Preregistered policy for 2-class C1 (chance = 0.50, floor = 0.65).
    const fn c1() -> Self {
        Self {
            chance_accuracy: 0.50,
            min_margin: 0.15,
            max_accuracy_loss: 0.02,
            max_energy_ratio: 0.90,
        }
    }

    /// Preregistered policy for `n_classes`-way SHD (floor = `1/C + 0.15`).
    fn shd(n_classes: usize) -> Self {
        assert!(n_classes >= 2, "SHD policy requires >= 2 classes");
        Self {
            chance_accuracy: 1.0 / n_classes as f64,
            min_margin: 0.15,
            max_accuracy_loss: 0.02,
            max_energy_ratio: 0.90,
        }
    }

    #[inline]
    fn non_chance_floor(self) -> f64 {
        self.chance_accuracy + self.min_margin
    }
}

/// Gate G5 verdict with explicit non-chance and Pareto failure modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateG5Verdict {
    Pass,
    Pilot,
    FailNonChanceFloor,
    FailParetoAccuracy,
    FailEnergyRatio,
}

impl GateG5Verdict {
    const fn as_str(self) -> &'static str {
        match self {
            GateG5Verdict::Pass => "PASS",
            GateG5Verdict::Pilot => "PILOT",
            GateG5Verdict::FailNonChanceFloor => "FAIL_NON_CHANCE_FLOOR",
            GateG5Verdict::FailParetoAccuracy => "FAIL_PARETO_ACCURACY",
            GateG5Verdict::FailEnergyRatio => "FAIL_ENERGY_RATIO",
        }
    }
}

fn evaluate_gate_g5(
    policy: GateG5Policy,
    sparse_accuracy: f64,
    baseline_accuracy: f64,
    sparse_inference_pj: f64,
    baseline_inference_pj: f64,
    pilot: bool,
) -> GateG5Verdict {
    assert!(
        policy.min_margin > 0.0 && policy.max_accuracy_loss >= 0.0,
        "GateG5Policy margins must be valid"
    );
    assert!(
        policy.max_energy_ratio > 0.0 && policy.max_energy_ratio < 1.0,
        "GateG5Policy max_energy_ratio must be in (0, 1)"
    );
    let floor = policy.non_chance_floor();
    if sparse_accuracy < floor || baseline_accuracy < floor {
        return GateG5Verdict::FailNonChanceFloor;
    }
    if baseline_accuracy - sparse_accuracy > policy.max_accuracy_loss + 1e-12 {
        return GateG5Verdict::FailParetoAccuracy;
    }
    if !(baseline_inference_pj.is_finite()
        && baseline_inference_pj > 0.0
        && sparse_inference_pj.is_finite()
        && sparse_inference_pj >= 0.0)
    {
        return GateG5Verdict::FailEnergyRatio;
    }
    let ratio = sparse_inference_pj / baseline_inference_pj;
    if ratio >= policy.max_energy_ratio {
        return GateG5Verdict::FailEnergyRatio;
    }
    if pilot {
        GateG5Verdict::Pilot
    } else {
        GateG5Verdict::Pass
    }
}

#[derive(Clone, Debug)]
struct ShdArmEfficiency {
    accuracy: f64,
    activity_sparsity: f32,
    n_params: usize,
    phased_work: PhasedWorkCounters,
    energy_proxy: EnergyProxyReport,
}

#[derive(Clone, Debug)]
struct ShdG5Comparison {
    dataset_label: String,
    n_train: usize,
    n_test: usize,
    n_classes: usize,
    hidden: usize,
    epochs: usize,
    policy: GateG5Policy,
    sparse: ShdArmEfficiency,
    dense_bptt: ShdArmEfficiency,
    energy_ratio: f64,
    verdict: GateG5Verdict,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let enabled = args.iter().any(|arg| arg == "--enable-efficiency")
        || env::var("BINN_OVERRIDE_G2_FOR")
            .map(|v| {
                v.split(',')
                    .any(|p| matches!(p.trim().to_ascii_lowercase().as_str(), "u20" | "all"))
            })
            .unwrap_or(false);
    let quick = args.iter().any(|arg| arg == "--quick");
    let shd_dir = args
        .windows(2)
        .find(|pair| pair[0] == "--shd-dir")
        .map(|pair| PathBuf::from(&pair[1]));
    let out = args
        .windows(2)
        .find(|pair| pair[0] == "--out")
        .map(|pair| PathBuf::from(&pair[1]))
        .unwrap_or_else(|| {
            PathBuf::from(if quick {
                "results/u20_efficiency_quick.md"
            } else {
                "results/u20_efficiency.md"
            })
        });
    let f1f5_out = args
        .windows(2)
        .find(|pair| pair[0] == "--f1-f5-out")
        .map(|pair| PathBuf::from(&pair[1]))
        .unwrap_or_else(|| {
            PathBuf::from(if quick {
                "results/f1_f5_systems_quick.md"
            } else {
                "results/f1_f5_systems.md"
            })
        });
    if !enabled {
        eprintln!("U18-U20 require --enable-efficiency (post-G2 exploratory override)");
        return ExitCode::from(2);
    }

    let n_cells = if quick { 128 } else { 512 };
    let (parallel_parity, sequential_secs, partitioned_secs, cut_edges, profile, always_par_secs) =
        partitioned_benchmark(n_cells);
    let scan_steps = if quick { 10_000 } else { 250_000 };
    let (scan_secs, scan_trace) = scan_benchmark(scan_steps);

    let config = if quick {
        Config::c1_quick()
    } else {
        Config::c1_default()
    };
    let report = Runner::new().run_c1(&config);
    let local = budget(&report.budgets, ConditionLabel::LocalAssembly);
    let dense = budget(&report.budgets, ConditionLabel::DenseLocal);
    let grad = budget(&report.budgets, ConditionLabel::GradientReference);
    let elig = budget(&report.budgets, ConditionLabel::EligibilityReference);
    let matched = report
        .budgets
        .iter()
        .find(|(label, _)| *label == ConditionLabel::DenseMatched)
        .map(|(_, budget)| budget);
    let matched_values: Vec<f32> = report
        .seeds
        .iter()
        .filter_map(|seed| seed.dense_matched)
        .collect();
    let matched_accuracy = (!matched_values.is_empty())
        .then(|| matched_values.iter().sum::<f32>() / matched_values.len() as f32);

    let c1_policy = GateG5Policy::c1();
    let c1_baseline_acc = matched_accuracy
        .map(f64::from)
        .unwrap_or_else(|| f64::from(report.summary.mean_dense));
    let c1_baseline_infer_pj = matched
        .map(|b| b.energy_proxy.inference_energy_pj)
        .unwrap_or(dense.energy_proxy.inference_energy_pj);
    let c1_g5_verdict = evaluate_gate_g5(
        c1_policy,
        f64::from(report.summary.mean_local),
        c1_baseline_acc,
        local.energy_proxy.inference_energy_pj,
        c1_baseline_infer_pj,
        quick,
    );

    let mut shd_logger = StructuredLogger::new();
    let shd_g5 = run_shd_g5_comparison(quick, shd_dir.as_deref(), &mut shd_logger);

    let local_f5 = Metrics::activity_compute_account(
        local.work,
        WorkCosts::unit(),
        local.n_cells,
        report.mean_activity_sparsity,
    );
    let dense_sparsity = report
        .seeds
        .iter()
        .map(|s| s.dense_activity_sparsity)
        .sum::<f32>()
        / report.seeds.len().max(1) as f32;
    let dense_f5 = Metrics::activity_compute_account(
        dense.work,
        WorkCosts::unit(),
        dense.n_cells,
        dense_sparsity,
    );
    let matched_f5 = matched.map(|b| {
        Metrics::activity_compute_account(b.work, WorkCosts::unit(), b.n_cells, dense_sparsity)
    });

    let speedup = if partitioned_secs > 0.0 {
        sequential_secs / partitioned_secs
    } else {
        0.0
    };
    let always_par_speedup = if always_par_secs > 0.0 {
        sequential_secs / always_par_secs
    } else {
        0.0
    };
    let energy_model = EnergyModel::horowitz_45nm_fp32();

    let markdown = format!(
        "# U18-U20 / Gate G5 — throughput, phased AC/MAC accounting, and non-chance SHD parity\n\n\
         **Exploratory post-G2 override.** C1 Gate G2 FAIL remains unchanged.\n\n\
         - schedule: {}\n\
         - C1 config hash: `{}`\n\
         - C1 Gate G5 verdict (chance-floor gated, floor {:.2}): **{}**\n\
         - SHD Gate G5 verdict (non-chance target, floor {:.2}): **{}**\n\
         - energy proxy disclosure: `{}`\n\
         - C1 activity sparsity: {:.4}\n\
         - C1 local accuracy: {:.4}\n\
         - C1 parameter-matched dense accuracy: {}\n\n\
         ## U18 partitioned delta engine (F1 adaptive)\n\n\
         | parity with sequential | graph cut edges | sequential seconds | adaptive partitioned seconds | always-rayon seconds |\n\
         |---|---:|---:|---:|---:|\n\
         | {} | {} | {:.6} | {:.6} | {:.6} |\n\n\
         Parallel threshold: `PARALLEL_CELL_THRESHOLD={}` distinct cells/tick.\n\n\
         ## U19 reset-aware scan training (F1 barriers)\n\n\
         | scanned steps | reset-free segments | sequential reset barriers | mean seg len | max seg len | barrier fraction | scan headroom | wall seconds |\n\
         |---:|---:|---:|---:|---:|---:|---:|---:|\n\
         | {} | {} | {} | {:.2} | {} | {:.6} | {:.6} | {:.6} |\n\n\
         ## U20 C1 phased AC/MAC and energy-proxy disclosure (diagnostic)\n\n\
         | condition | accuracy | activity sparsity | train AC | train MAC | train pJ (45nm proxy) | infer AC | infer MAC | infer pJ (45nm proxy) | train wall (s) | infer wall (s) | peak RSS bytes |\n\
         |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n\
         | local assembly | {:.4} | {:.4} | {} | {} | {:.2} | {} | {} | {:.2} | {:.6} | {:.6} | {} |\n\
         | dense local | {:.4} | {:.4} | {} | {} | {:.2} | {} | {} | {:.2} | {:.6} | {:.6} | {} |\n\
         | dense parameter-matched | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n\
         | gradient reference (BPTT) | {:.4} | 1.0000 | {} | {} | {:.2} | {} | {} | {:.2} | {:.6} | {:.6} | {} |\n\
         | eligibility reference (e-prop) | {:.4} | 1.0000 | {} | {} | {:.2} | {} | {} | {:.2} | {:.6} | {:.6} | {} |\n\n\
         ## Gate G5 non-chance SHD sparse-vs-dense parity\n\n\
         - dataset: `{}` (`n_train={}`, `n_test={}`, `n_classes={}`, `hidden={}`, `epochs={}`)\n\
         - policy: non-chance floor `{:.4}` (`chance={:.4} + margin={:.4}`), max Pareto accuracy loss `{:.4}`, max inference energy ratio `{:.2}`\n\
         - sparse/dense inference energy ratio (45nm proxy): **{:.4}**\n\
         - SHD Gate G5 verdict: **{}**\n\n\
         | arm | n_params | accuracy | activity sparsity | train AC | train MAC | train pJ (45nm proxy) | infer AC | infer MAC | infer pJ (45nm proxy) | train wall (s) | infer wall (s) | peak RSS bytes |\n\
         |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n\
         | sparse spiking (`ff+fixed`) | {} | {:.4} | {:.4} | {} | {} | {:.2} | {} | {} | {:.2} | {:.6} | {:.6} | {} |\n\
         | dense BPTT baseline (`ShdSuperSpikeCeiling`) | {} | {:.4} | {:.4} | {} | {} | {:.2} | {} | {} | {:.2} | {:.6} | {:.6} | {} |\n\n\
         ## F5 activity≠compute accounting (C1)\n\n\
         | condition | activity sparsity | event_work | naive_activity_work (N×a) | work_vs_activity_ratio | source_spikes | synaptic_deliveries |\n\
         |---|---:|---:|---:|---:|---:|---:|\n\
         | local assembly | {:.4} | {:.1} | {:.1} | {:.2} | {} | {} |\n\
         | dense local | {:.4} | {:.1} | {:.1} | {:.2} | {} | {} |\n\
         | dense parameter-matched | {} | {} | {} | {} | {} | {} |\n\n\
         **Disclosure:** All 45 nm CMOS picojoule figures are `{}` (Horowitz, ISSCC 2014: 0.9 pJ/FP32 AC, 4.6 pJ/FP32 MAC) — \
         modeled hardware proxies, **not** measured wall-plug energy — and are paired above with measured `wall_secs`, \
         `peak_rss_bytes`, and `activity_sparsity`. Gate G5 refuses `PASS` on chance-level C1 runs.\n",
        if quick { "PILOT" } else { "scientific" },
        config.hash_string(),
        c1_policy.non_chance_floor(),
        c1_g5_verdict.as_str(),
        shd_g5.policy.non_chance_floor(),
        shd_g5.verdict.as_str(),
        energy_model.disclosure,
        report.mean_activity_sparsity,
        report.summary.mean_local,
        matched_accuracy
            .map(|accuracy| format!("{accuracy:.4}"))
            .unwrap_or_else(|| "not-run".into()),
        parallel_parity,
        cut_edges,
        sequential_secs,
        partitioned_secs,
        always_par_secs,
        PARALLEL_CELL_THRESHOLD,
        scan_steps,
        scan_trace.segments,
        scan_trace.reset_barriers,
        scan_trace.mean_segment_len,
        scan_trace.max_segment_len,
        scan_trace.barrier_fraction,
        scan_trace.scan_headroom,
        scan_secs,
        // C1 local
        report.summary.mean_local,
        report.mean_activity_sparsity,
        local.phased_work.train.ac_ops,
        local.phased_work.train.mac_ops,
        local.energy_proxy.train_energy_pj,
        local.phased_work.inference.ac_ops,
        local.phased_work.inference.mac_ops,
        local.energy_proxy.inference_energy_pj,
        local.train_wall_secs,
        local.inference_wall_secs,
        local.peak_rss_bytes,
        // C1 dense
        report.summary.mean_dense,
        dense_sparsity,
        dense.phased_work.train.ac_ops,
        dense.phased_work.train.mac_ops,
        dense.energy_proxy.train_energy_pj,
        dense.phased_work.inference.ac_ops,
        dense.phased_work.inference.mac_ops,
        dense.energy_proxy.inference_energy_pj,
        dense.train_wall_secs,
        dense.inference_wall_secs,
        dense.peak_rss_bytes,
        // C1 dense matched
        matched_accuracy
            .map(|accuracy| format!("{accuracy:.4}"))
            .unwrap_or_else(|| "not-run".into()),
        matched_accuracy
            .map(|_| format!("{dense_sparsity:.4}"))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| b.phased_work.train.ac_ops.to_string())
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| b.phased_work.train.mac_ops.to_string())
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| format!("{:.2}", b.energy_proxy.train_energy_pj))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| b.phased_work.inference.ac_ops.to_string())
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| b.phased_work.inference.mac_ops.to_string())
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| format!("{:.2}", b.energy_proxy.inference_energy_pj))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| format!("{:.6}", b.train_wall_secs))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| format!("{:.6}", b.inference_wall_secs))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| b.peak_rss_bytes.to_string())
            .unwrap_or_else(|| "not-run".into()),
        // C1 gradient reference
        report.summary.mean_gradient_reference,
        grad.phased_work.train.ac_ops,
        grad.phased_work.train.mac_ops,
        grad.energy_proxy.train_energy_pj,
        grad.phased_work.inference.ac_ops,
        grad.phased_work.inference.mac_ops,
        grad.energy_proxy.inference_energy_pj,
        grad.train_wall_secs,
        grad.inference_wall_secs,
        grad.peak_rss_bytes,
        // C1 eligibility reference
        report.summary.mean_eligibility_reference,
        elig.phased_work.train.ac_ops,
        elig.phased_work.train.mac_ops,
        elig.energy_proxy.train_energy_pj,
        elig.phased_work.inference.ac_ops,
        elig.phased_work.inference.mac_ops,
        elig.energy_proxy.inference_energy_pj,
        elig.train_wall_secs,
        elig.inference_wall_secs,
        elig.peak_rss_bytes,
        // SHD Gate G5
        shd_g5.dataset_label,
        shd_g5.n_train,
        shd_g5.n_test,
        shd_g5.n_classes,
        shd_g5.hidden,
        shd_g5.epochs,
        shd_g5.policy.non_chance_floor(),
        shd_g5.policy.chance_accuracy,
        shd_g5.policy.min_margin,
        shd_g5.policy.max_accuracy_loss,
        shd_g5.policy.max_energy_ratio,
        shd_g5.energy_ratio,
        shd_g5.verdict.as_str(),
        shd_g5.sparse.n_params,
        shd_g5.sparse.accuracy,
        shd_g5.sparse.activity_sparsity,
        shd_g5.sparse.phased_work.train.ac_ops,
        shd_g5.sparse.phased_work.train.mac_ops,
        shd_g5.sparse.energy_proxy.train_energy_pj,
        shd_g5.sparse.phased_work.inference.ac_ops,
        shd_g5.sparse.phased_work.inference.mac_ops,
        shd_g5.sparse.energy_proxy.inference_energy_pj,
        shd_g5.sparse.energy_proxy.train_wall_secs,
        shd_g5.sparse.energy_proxy.inference_wall_secs,
        shd_g5.sparse.energy_proxy.peak_rss_bytes,
        shd_g5.dense_bptt.n_params,
        shd_g5.dense_bptt.accuracy,
        shd_g5.dense_bptt.activity_sparsity,
        shd_g5.dense_bptt.phased_work.train.ac_ops,
        shd_g5.dense_bptt.phased_work.train.mac_ops,
        shd_g5.dense_bptt.energy_proxy.train_energy_pj,
        shd_g5.dense_bptt.phased_work.inference.ac_ops,
        shd_g5.dense_bptt.phased_work.inference.mac_ops,
        shd_g5.dense_bptt.energy_proxy.inference_energy_pj,
        shd_g5.dense_bptt.energy_proxy.train_wall_secs,
        shd_g5.dense_bptt.energy_proxy.inference_wall_secs,
        shd_g5.dense_bptt.energy_proxy.peak_rss_bytes,
        // F5
        report.mean_activity_sparsity,
        local_f5.event_work,
        local_f5.naive_activity_work,
        local_f5.work_vs_activity_ratio,
        local.work.source_spikes,
        local.work.synaptic_deliveries,
        dense_sparsity,
        dense_f5.event_work,
        dense_f5.naive_activity_work,
        dense_f5.work_vs_activity_ratio,
        dense.work.source_spikes,
        dense.work.synaptic_deliveries,
        matched_accuracy
            .map(|_| format!("{dense_sparsity:.4}"))
            .unwrap_or_else(|| "not-run".into()),
        matched_f5
            .map(|a| format!("{:.1}", a.event_work))
            .unwrap_or_else(|| "not-run".into()),
        matched_f5
            .map(|a| format!("{:.1}", a.naive_activity_work))
            .unwrap_or_else(|| "not-run".into()),
        matched_f5
            .map(|a| format!("{:.2}", a.work_vs_activity_ratio))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| b.work.source_spikes.to_string())
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| b.work.synaptic_deliveries.to_string())
            .unwrap_or_else(|| "not-run".into()),
        energy_model.disclosure,
    );
    if let Some(parent) = out.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(error) = fs::write(&out, &markdown) {
        eprintln!("failed to write {}: {error}", out.display());
        return ExitCode::from(1);
    }

    let systems_note = format!(
        "# Engine F1 / F5 systems (P2 engineering)\n\n\
         **Non-claims:** engineering measurement only — not biology, not a G2/G4 reopen, \
         not a neuromorphic energy claim. Modeled work is a software work proxy.\n\n\
         - schedule: {}\n\
         - companion U18–U20 note: `{}`\n\
         - C1 config hash: `{}` (unchanged kill-gate family)\n\n\
         ## F1 — reset-barrier / parallelism headroom\n\n\
         ### Same-tick engine delta buckets\n\n\
         | metric | value |\n\
         |---|---:|\n\
         | sequential wall (s) | {:.6} |\n\
         | adaptive partitioned wall (s) | {:.6} |\n\
         | always-rayon partitioned wall (s) | {:.6} |\n\
         | adaptive / sequential speedup | {:.3} |\n\
         | always-rayon / sequential speedup | {:.3} |\n\
         | parity with sequential | {} |\n\
         | ticks with events | {} |\n\
         | parallel ticks (≥ threshold) | {} |\n\
         | sequential thin ticks | {} |\n\
         | mean width (distinct cells/tick) | {:.2} |\n\
         | max width | {} |\n\
         | width headroom (mean/threshold, cap 1) | {:.3} |\n\
         | PARALLEL_CELL_THRESHOLD | {} |\n\n\
         **Reading:** width headroom near 1 means many buckets meet the parallel \
         threshold; values ≪ 1 mean the stream is thin-tick dominated. Cross-tick \
         spike reset / fan-out remains a sequential barrier. Adaptive path skips \
         rayon on thin ticks (safe; determinism preserved).\n\n\
         ### Reset-aware scan (U19)\n\n\
         | metric | value |\n\
         |---|---:|\n\
         | steps | {} |\n\
         | reset barriers | {} |\n\
         | segments | {} |\n\
         | mean segment length | {:.2} |\n\
         | max segment length | {} |\n\
         | parallelizable steps (len > chunk) | {} |\n\
         | barrier fraction | {:.6} |\n\
         | scan headroom (1 − barrier fraction) | {:.6} |\n\
         | wall seconds | {:.6} |\n\n\
         ## F5 — activity ≠ compute\n\n\
         | condition | activity | event_work | naive N×a | ratio |\n\
         |---|---:|---:|---:|---:|\n\
         | local | {:.4} | {:.1} | {:.1} | {:.2} |\n\
         | dense-local | {:.4} | {:.1} | {:.1} | {:.2} |\n\n\
         Ratio ≫ 1: counting active cells understates queue/delivery/update work.\n\n\
         ## How to reproduce\n\n\
         ```bash\n\
         cargo run --release -p binn-lab --bin efficiency -- --enable-efficiency --out results/u20_efficiency.md\n\
         cargo bench -p binn-engine --bench f1_parallelism\n\
         cargo test -p binn-engine -p binn-learn --lib\n\
         cargo test -p binn-lab --test override_refuse\n\
         # optional Polars summary:\n\
         cargo test -p binn-lab --features tables harvest -- --nocapture\n\
         ```\n\n\
         ## Remaining limits\n\n\
         - Cross-tick causality (synaptic delay + spike reset) is still sequential.\n\
         - Scan headroom is a timeline fraction, not measured wall-clock speedup.\n\
         - Adaptive rayon helps thin streams vs always-rayon; delta-bucket grouping \
           still costs vs bare `step_until`, so sequential often remains fastest on CPU.\n\
         - Synaptic fan-out can widen ticks and erase thin-tick headroom — F1 timing \
           microbench uses a no-cascade schedule to isolate the barrier.\n\
         - G2 FAIL stands; C1 Gate G5 refuses PASS below the non-chance floor.\n",
        if quick { "PILOT" } else { "scientific" },
        out.display(),
        config.hash_string(),
        sequential_secs,
        partitioned_secs,
        always_par_secs,
        speedup,
        always_par_speedup,
        parallel_parity,
        profile.ticks_with_events,
        profile.parallel_ticks,
        profile.sequential_ticks,
        profile.mean_width(),
        profile.max_width,
        profile.width_headroom(),
        PARALLEL_CELL_THRESHOLD,
        scan_steps,
        scan_trace.reset_barriers,
        scan_trace.segments,
        scan_trace.mean_segment_len,
        scan_trace.max_segment_len,
        scan_trace.parallelizable_steps,
        scan_trace.barrier_fraction,
        scan_trace.scan_headroom,
        scan_secs,
        report.mean_activity_sparsity,
        local_f5.event_work,
        local_f5.naive_activity_work,
        local_f5.work_vs_activity_ratio,
        dense_sparsity,
        dense_f5.event_work,
        dense_f5.naive_activity_work,
        dense_f5.work_vs_activity_ratio,
    );
    if let Some(parent) = f1f5_out.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(error) = fs::write(&f1f5_out, systems_note) {
        eprintln!("failed to write {}: {error}", f1f5_out.display());
        return ExitCode::from(1);
    }

    // Optional Polars CSV summary when built with `--features tables`.
    #[cfg(feature = "tables")]
    {
        if let Err(error) = write_polars_summary(
            &f1f5_out.with_extension("csv"),
            sequential_secs,
            partitioned_secs,
            always_par_secs,
            &profile,
            &scan_trace,
            &local_f5,
            &dense_f5,
            local,
            dense,
            &shd_g5,
        ) {
            eprintln!("polars summary skipped: {error}");
        }
    }

    println!("U18 sequential parity: {parallel_parity}");
    println!("F1 adaptive speedup: {speedup:.3}x (always-rayon {always_par_speedup:.3}x)");
    println!(
        "F1 scan headroom: {:.4} (barriers {})",
        scan_trace.scan_headroom, scan_trace.reset_barriers
    );
    println!(
        "F5 local work_vs_activity: {:.2}",
        local_f5.work_vs_activity_ratio
    );
    println!("C1 G5 verdict: {}", c1_g5_verdict.as_str());
    println!(
        "SHD G5 verdict: {} (sparse acc={:.4}, dense acc={:.4}, infer energy ratio={:.4})",
        shd_g5.verdict.as_str(),
        shd_g5.sparse.accuracy,
        shd_g5.dense_bptt.accuracy,
        shd_g5.energy_ratio
    );
    println!("results note: {}", out.display());
    println!("F1/F5 systems note: {}", f1f5_out.display());
    ExitCode::SUCCESS
}

fn load_or_synthesize_shd(quick: bool, shd_dir: Option<&std::path::Path>) -> (ShdSplit, String) {
    let dir = shd_dir.map(PathBuf::from).unwrap_or_else(default_shd_dir);
    let max_train = if quick { Some(128) } else { Some(512) };
    let max_test = if quick { Some(64) } else { Some(256) };
    if let Ok(split) = load_shd_split_capped(&dir, max_train, max_test) {
        let label = if split.fixture {
            format!("shd-fixture({})", dir.display())
        } else {
            format!("shd-cache({})", dir.display())
        };
        return (split, label);
    }
    let (n_in, t, n_classes, n_train, n_test) = if quick {
        (64, 20, 8, 96, 48)
    } else {
        (128, 32, 10, 240, 120)
    };
    (
        synthesize_fixture(n_in, t, n_classes, n_train, n_test, 0x54D0_6500),
        "shd-synthetic-fixture".to_string(),
    )
}

fn dense_shd_sample_to_matched(sample: &ShdSample) -> MatchedShdSample {
    let mut frames = Vec::with_capacity(sample.t);
    for t in 0..sample.t {
        let row = sample.frame(t);
        let mut active = Vec::new();
        for (c, &val) in row.iter().enumerate() {
            if val != 0.0 {
                active.push((c, val));
            }
        }
        frames.push(active);
    }
    MatchedShdSample::new(sample.label, frames, sample.n_in, 2.0)
}

fn run_shd_g5_comparison(
    quick: bool,
    shd_dir: Option<&std::path::Path>,
    logger: &mut StructuredLogger,
) -> ShdG5Comparison {
    let (split, dataset_label) = load_or_synthesize_shd(quick, shd_dir);
    let hidden = if quick { 32 } else { 64 };
    let epochs = if quick { 10 } else { 18 };
    let n_in = split.n_in;
    let t_steps = split.t;
    let n_classes = split.n_classes;
    let n_params = hidden * n_in + n_classes * hidden + n_classes;
    let energy_model = EnergyModel::horowitz_45nm_fp32();

    // --- Arm 1: Sparse spiking SHD (`ff+fixed`) ------------------------------
    let matched_train: Vec<MatchedShdSample> = split
        .train
        .iter()
        .map(dense_shd_sample_to_matched)
        .collect();
    let matched_test: Vec<MatchedShdSample> =
        split.test.iter().map(dense_shd_sample_to_matched).collect();

    let rss_sparse_0 = peak_rss_bytes();
    let base_weights = ShdMatchedWeights::deterministic(n_in, hidden, n_classes, 0x54D0_A101);
    let mut sparse_weights =
        ShdArmWeights::new(base_weights, MatchedArm::FF_FIXED, Vec::new()).expect("ff+fixed arm");
    let mut adam = ShdArmAdam::new(&sparse_weights);
    let mut workspace = ShdArmWorkspace::default();
    let mut sparse_train_ops = OpCounters::default();
    let train_t0 = Instant::now();
    for _epoch in 0..epochs {
        for sample in &matched_train {
            let layout = ShdArmWeightLayout::prepare(&sparse_weights);
            let (_loss, grad) = shd_matched_loss_only_and_gradient_arm_tau_with_workspace(
                &sparse_weights,
                &layout,
                sample,
                1.0,
                MATCHED_PHYSICAL_TAU_MS,
                &mut workspace,
            )
            .expect("shd sparse train step");
            let _ = adam.update(&mut sparse_weights, &grad, 5e-3, 0.0);
            let active_in: u64 = sample.frames.iter().map(|f| f.len() as u64).sum();
            let fwd_ac = active_in.saturating_mul(hidden as u64);
            let fwd_mac = (2 * t_steps * hidden + n_classes * hidden) as u64;
            sparse_train_ops = sparse_train_ops.saturating_add(OpCounters {
                ac_ops: fwd_ac.saturating_mul(2),
                mac_ops: fwd_mac.saturating_mul(2).saturating_add(n_params as u64),
                routing_events: active_in,
                cell_updates: (t_steps * hidden) as u64,
                plasticity_updates: n_params as u64,
            });
        }
    }
    let sparse_train_wall = train_t0.elapsed().as_secs_f64();

    let eval_layout = ShdArmWeightLayout::prepare(&sparse_weights);
    let infer_t0 = Instant::now();
    let mut sparse_correct = 0usize;
    let mut sparse_rate_sum = 0.0_f64;
    let mut sparse_fwd_counts = ForwardOpCounts::default();
    for sample in &matched_test {
        let (fwd, _, ops) = shd_matched_forward_arm_tau_counted(
            &sparse_weights,
            &eval_layout,
            sample,
            MATCHED_PHYSICAL_TAU_MS,
        )
        .expect("shd sparse eval");
        if fwd.prediction == sample.label as usize {
            sparse_correct += 1;
        }
        sparse_rate_sum +=
            fwd.rates.iter().map(|&r| f64::from(r)).sum::<f64>() / hidden.max(1) as f64;
        sparse_fwd_counts = sparse_fwd_counts.saturating_add(ops);
    }
    let sparse_infer_wall = infer_t0.elapsed().as_secs_f64();
    let sparse_peak_rss = peak_rss_bytes().max(rss_sparse_0);
    let sparse_acc = sparse_correct as f64 / matched_test.len().max(1) as f64;
    let sparse_activity = (sparse_rate_sum / matched_test.len().max(1) as f64) as f32;
    let sparse_phased = PhasedWorkCounters {
        train: sparse_train_ops,
        inference: OpCounters {
            ac_ops: sparse_fwd_counts.ac_ops,
            mac_ops: sparse_fwd_counts.mac_ops,
            routing_events: sparse_fwd_counts.routing_events,
            cell_updates: sparse_fwd_counts.cell_updates,
            plasticity_updates: 0,
        },
    };
    let sparse_energy = Metrics::phased_energy_proxy(
        sparse_phased,
        &energy_model,
        sparse_train_wall,
        sparse_infer_wall,
        sparse_peak_rss,
    );

    // --- Arm 2: Parameter-matched dense BPTT baseline (`ShdSuperSpikeCeiling`) ---
    let dense_train: Vec<_> = split.train.iter().map(shd_sample_to_example).collect();
    let dense_test: Vec<_> = split.test.iter().map(shd_sample_to_example).collect();
    let rss_dense_0 = peak_rss_bytes();
    let dense_cfg = ShdTrainConfig {
        hidden,
        n_classes,
        lr: 0.08,
        beta: 4.0,
        epochs,
    };
    let mut dense_model = ShdSuperSpikeCeiling::new(&dense_train[0], dense_cfg, 0x54D0_B202);
    let d_train_t0 = Instant::now();
    dense_model.train(epochs, &dense_train);
    let dense_train_wall = d_train_t0.elapsed().as_secs_f64();
    let d_infer_t0 = Instant::now();
    let dense_report = dense_model.evaluate(&dense_test);
    let dense_infer_wall = d_infer_t0.elapsed().as_secs_f64();
    let dense_peak_rss = peak_rss_bytes().max(rss_dense_0);

    // Dense forward MACs per example: input matmul (T*H*N_IN) + decay (T*H) +
    // rate pooling (T*H) + linear readout (N_CLASSES*H).
    let dense_fwd_macs_per_example =
        (t_steps * hidden * n_in + 2 * t_steps * hidden + n_classes * hidden) as u64;
    let dense_train_examples = (epochs * dense_train.len()) as u64;
    let dense_test_examples = dense_test.len() as u64;
    let dense_train_plasticity = dense_train_examples.saturating_mul(n_params as u64);
    let dense_phased = PhasedWorkCounters {
        train: OpCounters {
            ac_ops: 0,
            mac_ops: dense_train_examples
                .saturating_mul(dense_fwd_macs_per_example.saturating_mul(2))
                .saturating_add(dense_train_plasticity),
            routing_events: 0,
            cell_updates: dense_train_examples.saturating_mul((t_steps * hidden) as u64),
            plasticity_updates: dense_train_plasticity,
        },
        inference: OpCounters {
            ac_ops: 0,
            mac_ops: dense_test_examples.saturating_mul(dense_fwd_macs_per_example),
            routing_events: 0,
            cell_updates: dense_test_examples.saturating_mul((t_steps * hidden) as u64),
            plasticity_updates: 0,
        },
    };
    let dense_energy = Metrics::phased_energy_proxy(
        dense_phased,
        &energy_model,
        dense_train_wall,
        dense_infer_wall,
        dense_peak_rss,
    );

    // GC7: log both SHD arms through StructuredLogger with activity_sparsity.
    for (cond, acc, sparsity, energy) in [
        (
            "shd_sparse_ff_fixed",
            sparse_acc as f32,
            sparse_activity,
            &sparse_energy,
        ),
        (
            "shd_dense_superspike_bptt",
            dense_report.accuracy,
            1.0_f32,
            &dense_energy,
        ),
    ] {
        let mut entry = RunLog::new("g5-shd-parity", 0, cond).with_activity_sparsity(sparsity);
        entry.accuracy = acc;
        entry.note = format!(
            "infer_pj={:.2}_wall_secs={:.4}_peak_rss={}",
            energy.inference_energy_pj, energy.wall_secs, energy.peak_rss_bytes
        );
        let _ = logger
            .emit_results(&entry)
            .expect("GC7 activity_sparsity set");
    }

    let policy = GateG5Policy::shd(n_classes);
    let energy_ratio = if dense_energy.inference_energy_pj > 0.0 {
        sparse_energy.inference_energy_pj / dense_energy.inference_energy_pj
    } else {
        f64::INFINITY
    };
    let verdict = evaluate_gate_g5(
        policy,
        sparse_acc,
        f64::from(dense_report.accuracy),
        sparse_energy.inference_energy_pj,
        dense_energy.inference_energy_pj,
        quick,
    );

    ShdG5Comparison {
        dataset_label,
        n_train: split.train.len(),
        n_test: split.test.len(),
        n_classes,
        hidden,
        epochs,
        policy,
        sparse: ShdArmEfficiency {
            accuracy: sparse_acc,
            activity_sparsity: sparse_activity,
            n_params,
            phased_work: sparse_phased,
            energy_proxy: sparse_energy,
        },
        dense_bptt: ShdArmEfficiency {
            accuracy: f64::from(dense_report.accuracy),
            activity_sparsity: 1.0,
            n_params,
            phased_work: dense_phased,
            energy_proxy: dense_energy,
        },
        energy_ratio,
        verdict,
    }
}

fn budget(
    budgets: &[(ConditionLabel, binn_lab::BudgetDisclosure)],
    label: ConditionLabel,
) -> &binn_lab::BudgetDisclosure {
    budgets
        .iter()
        .find(|(candidate, _)| *candidate == label)
        .map(|(_, budget)| budget)
        .expect("condition budget")
}

fn build_connected_engines(n_cells: usize) -> (Csr, Engine, Engine, Engine) {
    // Disconnected graph for F1 timing: force-spikes do not cascade into
    // wide delivery buckets. Connectivity is still installed (empty CSR) so the
    // partitioned path exercises the real engine API; parity is checked against
    // sequential on the same schedule.
    let conn = Csr::from_adjacency(&(0..n_cells).map(|_| Vec::<u32>::new()).collect::<Vec<_>>());
    let weights: Vec<f32> = Vec::new();
    let mut sequential = Engine::with_cells(n_cells);
    sequential.set_connectivity(conn.clone(), weights.clone());
    let mut partitioned = Engine::with_cells(n_cells);
    partitioned.set_connectivity(conn.clone(), weights.clone());
    let mut always_par = Engine::with_cells(n_cells);
    always_par.set_connectivity(conn.clone(), weights);
    // Mostly thin ticks (1 cell), with occasional wide bursts (≥ threshold).
    let n_events = n_cells * 4;
    for i in 0..n_events {
        let in_burst = i % 64 < PARALLEL_CELL_THRESHOLD;
        let (cell, tick) = if in_burst {
            let burst_id = i / 64;
            let slot = i % PARALLEL_CELL_THRESHOLD;
            ((slot % n_cells) as u32, 1 + burst_id as u64)
        } else {
            ((i * 17 % n_cells) as u32, 1_000 + i as u64)
        };
        sequential.force_spike(cell, tick);
        partitioned.force_spike(cell, tick);
        always_par.force_spike(cell, tick);
    }
    (conn, sequential, partitioned, always_par)
}

fn partitioned_benchmark(n_cells: usize) -> (bool, f64, f64, usize, ParallelismProfile, f64) {
    let (conn, mut sequential, mut partitioned, mut always_par) = build_connected_engines(n_cells);
    let until = 1_000 + (n_cells * 4) as u64;
    let start = Instant::now();
    let seq_spikes = sequential.step_until(until);
    let sequential_secs = start.elapsed().as_secs_f64();
    let plan = PartitionPlan::degree_balanced(&conn, 4);
    let start = Instant::now();
    let (par_spikes, profile) = partitioned.step_until_partitioned_profiled(until, &plan);
    let partitioned_secs = start.elapsed().as_secs_f64();
    // Legacy always-rayon path on the same schedule (threshold=1 ⇒ every
    // non-empty bucket uses rayon). Fair before/after for F1 adaptive.
    let start = Instant::now();
    let (always_spikes, _) = always_par.step_until_partitioned_threshold(until, &plan, 1);
    let always_par_secs = start.elapsed().as_secs_f64();
    assert_eq!(
        always_spikes, seq_spikes,
        "always-rayon path must preserve sequential observables"
    );

    (
        seq_spikes == par_spikes && sequential.work() == partitioned.work(),
        sequential_secs,
        partitioned_secs,
        plan.cut_edges(),
        profile,
        always_par_secs,
    )
}

fn scan_benchmark(n_steps: usize) -> (f64, binn_learn::ScanTrainingTrace) {
    let inputs: Vec<f32> = (0..n_steps)
        .map(|i| ((i * 37 % 101) as f32 / 101.0) - 0.5)
        .collect();
    let resets: Vec<bool> = (0..n_steps).map(|i| i % 997 == 996).collect();
    let start = Instant::now();
    let trace = forward_scan_training(&inputs, &resets, 0.0, 0.0, 20.0, 1.0);
    (start.elapsed().as_secs_f64(), trace)
}

#[cfg(feature = "tables")]
#[allow(clippy::too_many_arguments)]
fn write_polars_summary(
    path: &std::path::Path,
    sequential_secs: f64,
    partitioned_secs: f64,
    always_par_secs: f64,
    profile: &ParallelismProfile,
    scan: &binn_learn::ScanTrainingTrace,
    local_f5: &binn_data::ActivityComputeAccount,
    dense_f5: &binn_data::ActivityComputeAccount,
    c1_local: &binn_lab::BudgetDisclosure,
    c1_dense: &binn_lab::BudgetDisclosure,
    shd: &ShdG5Comparison,
) -> Result<(), String> {
    use binn_lab::harvest::write_csv;
    use polars::prelude::*;

    let mut df = DataFrame::new(vec![
        Series::new(
            "metric".into(),
            vec![
                "sequential_secs",
                "adaptive_partitioned_secs",
                "always_rayon_secs",
                "mean_width",
                "width_headroom",
                "scan_barrier_fraction",
                "scan_headroom",
                "local_work_vs_activity",
                "dense_work_vs_activity",
                "c1_local_train_ac_ops",
                "c1_local_train_mac_ops",
                "c1_local_infer_ac_ops",
                "c1_local_infer_mac_ops",
                "c1_local_infer_energy_pj_45nm",
                "c1_local_wall_secs",
                "c1_local_peak_rss_bytes",
                "c1_dense_infer_energy_pj_45nm",
                "shd_sparse_accuracy",
                "shd_sparse_activity_sparsity",
                "shd_sparse_train_ac_ops",
                "shd_sparse_train_mac_ops",
                "shd_sparse_infer_ac_ops",
                "shd_sparse_infer_mac_ops",
                "shd_sparse_infer_energy_pj_45nm",
                "shd_sparse_wall_secs",
                "shd_sparse_peak_rss_bytes",
                "shd_dense_accuracy",
                "shd_dense_infer_mac_ops",
                "shd_dense_infer_energy_pj_45nm",
                "shd_dense_wall_secs",
                "shd_dense_peak_rss_bytes",
                "shd_infer_energy_ratio",
            ],
        )
        .into(),
        Series::new(
            "value".into(),
            vec![
                sequential_secs,
                partitioned_secs,
                always_par_secs,
                profile.mean_width(),
                profile.width_headroom(),
                scan.barrier_fraction,
                scan.scan_headroom,
                local_f5.work_vs_activity_ratio,
                dense_f5.work_vs_activity_ratio,
                c1_local.phased_work.train.ac_ops as f64,
                c1_local.phased_work.train.mac_ops as f64,
                c1_local.phased_work.inference.ac_ops as f64,
                c1_local.phased_work.inference.mac_ops as f64,
                c1_local.energy_proxy.inference_energy_pj,
                c1_local.wall_secs,
                c1_local.peak_rss_bytes as f64,
                c1_dense.energy_proxy.inference_energy_pj,
                shd.sparse.accuracy,
                f64::from(shd.sparse.activity_sparsity),
                shd.sparse.phased_work.train.ac_ops as f64,
                shd.sparse.phased_work.train.mac_ops as f64,
                shd.sparse.phased_work.inference.ac_ops as f64,
                shd.sparse.phased_work.inference.mac_ops as f64,
                shd.sparse.energy_proxy.inference_energy_pj,
                shd.sparse.energy_proxy.wall_secs,
                shd.sparse.energy_proxy.peak_rss_bytes as f64,
                shd.dense_bptt.accuracy,
                shd.dense_bptt.phased_work.inference.mac_ops as f64,
                shd.dense_bptt.energy_proxy.inference_energy_pj,
                shd.dense_bptt.energy_proxy.wall_secs,
                shd.dense_bptt.energy_proxy.peak_rss_bytes as f64,
                shd.energy_ratio,
            ],
        )
        .into(),
    ])
    .map_err(|e| e.to_string())?;
    write_csv(&mut df, path).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_g5_refuses_pass_on_chance_level_c1() {
        let policy = GateG5Policy::c1();
        // Even with 10x lower inference energy, chance-level C1 (~0.50) must be rejected.
        let verdict = evaluate_gate_g5(policy, 0.50, 0.50, 100.0, 1_000.0, false);
        assert_eq!(verdict, GateG5Verdict::FailNonChanceFloor);
        assert_ne!(verdict, GateG5Verdict::Pass);
    }

    #[test]
    fn gate_g5_enforces_pareto_loss_and_energy_ratio_bars() {
        let policy = GateG5Policy::shd(20);
        // Clears floor (0.20), within 0.02 loss bar, energy ratio 0.50 < 0.90 -> PASS.
        assert_eq!(
            evaluate_gate_g5(policy, 0.81, 0.82, 500.0, 1_000.0, false),
            GateG5Verdict::Pass
        );
        // Same metrics in pilot mode -> PILOT (never PASS).
        assert_eq!(
            evaluate_gate_g5(policy, 0.81, 0.82, 500.0, 1_000.0, true),
            GateG5Verdict::Pilot
        );
        // Exceeds Pareto accuracy loss bar (0.05 > 0.02) -> FAIL_PARETO_ACCURACY.
        assert_eq!(
            evaluate_gate_g5(policy, 0.77, 0.82, 500.0, 1_000.0, false),
            GateG5Verdict::FailParetoAccuracy
        );
        // Energy ratio 0.95 >= 0.90 -> FAIL_ENERGY_RATIO.
        assert_eq!(
            evaluate_gate_g5(policy, 0.82, 0.82, 950.0, 1_000.0, false),
            GateG5Verdict::FailEnergyRatio
        );
    }

    #[test]
    fn shd_g5_comparison_clears_non_chance_floor_and_reports_phased_ops() {
        let mut logger = StructuredLogger::new();
        let cmp = run_shd_g5_comparison(true, None, &mut logger);
        assert_eq!(cmp.sparse.n_params, cmp.dense_bptt.n_params);
        assert!(
            cmp.sparse.accuracy >= cmp.policy.non_chance_floor(),
            "sparse SHD accuracy {:.4} did not clear floor {:.4}",
            cmp.sparse.accuracy,
            cmp.policy.non_chance_floor()
        );
        assert!(
            cmp.dense_bptt.accuracy >= cmp.policy.non_chance_floor(),
            "dense SHD accuracy {:.4} did not clear floor {:.4}",
            cmp.dense_bptt.accuracy,
            cmp.policy.non_chance_floor()
        );
        assert!(cmp.sparse.phased_work.inference.ac_ops > 0);
        assert!(cmp.sparse.phased_work.inference.mac_ops > 0);
        assert!(cmp.dense_bptt.phased_work.inference.mac_ops > 0);
        assert!(cmp.sparse.energy_proxy.inference_energy_pj > 0.0);
        assert!(cmp.dense_bptt.energy_proxy.inference_energy_pj > 0.0);
        assert!(
            cmp.energy_ratio < 1.0,
            "expected sparse < dense inference energy, got {:.4}",
            cmp.energy_ratio
        );
        assert_eq!(
            logger.lines().len(),
            2,
            "GC7 logger must record both SHD arms"
        );
    }
}
