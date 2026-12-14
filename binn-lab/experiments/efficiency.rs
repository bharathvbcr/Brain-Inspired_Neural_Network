//! U18-U20 / Gate G5 multi-task Pareto efficiency harness + P2 Engine F1/F5 systems.
//!
//! Reports:
//! - Deterministic partitioned-engine parity and reset-aware scan headroom (U18/U19/F1)
//! - Declarative multi-task Gate G5 Pareto suite combining:
//!   1. `c1_diagnostic_control` — labeled diagnostic control (never eligible for PASS when at chance)
//!   2. `temporal_coincidence_non_chance` — non-chance temporal classification (e-prop vs BPTT)
//!   3. `shd_fixture_non_chance` — non-chance SHD fixture (e-prop vs SuperSpike BPTT)
//! - Exact in-loop `OpLedger` train/inference AC & MAC counts, Horowitz (ISSCC 2014)
//!   45 nm CMOS energy proxies (FP32 default + FP16/INT8 sensitivity), 95% CIs,
//!   `wall_secs`, `peak_rss_bytes`, and GC7 `activity_sparsity` via `StructuredLogger::emit_results`.
//!
//! Does **not** reopen C1 Gate G2 or Gate G4 kill gates.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

#[cfg(test)]
use binn_core::OpLedger;
use binn_core::{Csr, OpBucket};
use binn_data::{
    synthesize_fixture, EnergyModel, Metrics, ParetoGateConfig, ParetoGateEvaluator,
    ParetoGateResult, ParetoSeedObservation, ParetoVerdict, WorkCosts, ENERGY_PROXY_DISCLOSURE,
};
use binn_engine::{Engine, ParallelismProfile, PartitionPlan, PARALLEL_CELL_THRESHOLD};
use binn_lab::{
    freeze_trials, peak_rss_bytes, samples_to_gradient_examples, ConditionLabel, Config, RunLog,
    Runner, StructuredLogger,
};
use binn_learn::{
    forward_scan_training, EpropReference, ShdEpropCeiling, ShdExample, ShdSuperSpikeCeiling,
    ShdTrainConfig, SurrogateLifReference, DEFAULT_EPROP_BETA, DEFAULT_SURROGATE_BETA,
};

struct TaskEvaluation {
    spec: ParetoGateConfig,
    candidate_label: &'static str,
    baseline_label: &'static str,
    observations: Vec<ParetoSeedObservation>,
    result: ParetoGateResult,
}

impl TaskEvaluation {
    fn mean_candidate_train(&self) -> OpBucket {
        mean_bucket(self.observations.iter().map(|o| &o.candidate_ledger.train))
    }

    fn mean_candidate_inference(&self) -> OpBucket {
        mean_bucket(
            self.observations
                .iter()
                .map(|o| &o.candidate_ledger.inference),
        )
    }

    fn mean_baseline_train(&self) -> OpBucket {
        mean_bucket(self.observations.iter().map(|o| &o.baseline_ledger.train))
    }

    fn mean_baseline_inference(&self) -> OpBucket {
        mean_bucket(
            self.observations
                .iter()
                .map(|o| &o.baseline_ledger.inference),
        )
    }
}

fn mean_bucket<'a>(buckets: impl Iterator<Item = &'a OpBucket>) -> OpBucket {
    let mut count = 0u64;
    let mut ac = 0u128;
    let mut mac = 0u128;
    let mut routing = 0u128;
    let mut cells = 0u128;
    let mut plast = 0u128;
    for b in buckets {
        count += 1;
        ac += u128::from(b.ac_ops);
        mac += u128::from(b.mac_ops);
        routing += u128::from(b.routing_events);
        cells += u128::from(b.cell_updates);
        plast += u128::from(b.plasticity_updates);
    }
    if count == 0 {
        return OpBucket::new();
    }
    let d = u128::from(count);
    OpBucket {
        ac_ops: (ac / d).min(u128::from(u64::MAX)) as u64,
        mac_ops: (mac / d).min(u128::from(u64::MAX)) as u64,
        routing_events: (routing / d).min(u128::from(u64::MAX)) as u64,
        cell_updates: (cells / d).min(u128::from(u64::MAX)) as u64,
        plasticity_updates: (plast / d).min(u128::from(u64::MAX)) as u64,
    }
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
    let json_out = args
        .windows(2)
        .find(|pair| pair[0] == "--json-out")
        .map(|pair| PathBuf::from(&pair[1]))
        .unwrap_or_else(|| out.with_extension("json"));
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

    let local_f5 = Metrics::activity_compute_account_from_ledger(
        &local.op_ledger,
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
    let dense_f5 = Metrics::activity_compute_account_from_ledger(
        &dense.op_ledger,
        WorkCosts::unit(),
        dense.n_cells,
        dense_sparsity,
    );
    let matched_f5 = matched.map(|b| {
        Metrics::activity_compute_account_from_ledger(
            &b.op_ledger,
            WorkCosts::unit(),
            b.n_cells,
            dense_sparsity,
        )
    });

    // --- Declarative multi-task Gate G5 Pareto suite ---
    let mut logger = StructuredLogger::new();
    let energy_model = EnergyModel::horowitz_45nm_fp32();
    let n_pareto_seeds = if quick { 3usize } else { 5usize };

    let c1_task = build_c1_diagnostic_task(
        &report,
        local,
        matched.unwrap_or(dense),
        &energy_model,
        &mut logger,
    );
    let temporal_task =
        run_temporal_coincidence_task(quick, n_pareto_seeds, &energy_model, &mut logger);
    let shd_task = run_shd_fixture_task(quick, n_pareto_seeds, &energy_model, &mut logger);

    let tasks = vec![c1_task, temporal_task, shd_task];

    let non_diagnostic_tasks: Vec<&TaskEvaluation> = tasks
        .iter()
        .filter(|t| !t.spec.diagnostic_control_only)
        .collect();
    let all_non_diagnostic_pass = !non_diagnostic_tasks.is_empty()
        && non_diagnostic_tasks
            .iter()
            .all(|t| t.result.verdict == ParetoVerdict::Pass);
    let overall_verdict = if quick {
        "PILOT"
    } else if all_non_diagnostic_pass {
        "PASS"
    } else {
        "FAIL"
    };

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

    let mut markdown = format!(
        "# U18-U20 / Gate G5 — multi-task Pareto efficiency suite\n\n\
         **Exploratory post-G2 override.** C1 Gate G2 FAIL and Gate G4 verdicts remain unchanged.\n\n\
         - schedule: {}\n\
         - C1 config hash: `{}`\n\
         - overall Gate G5 Pareto verdict: **{}**\n\
         - default energy proxy model: `{}` ({:.2} pJ/AC, {:.2} pJ/MAC)\n\
         - proxy disclosure: {}\n\
         - GC7 structured log records emitted: {}\n\n\
         ## Gate G5 multi-task Pareto summary\n\n\
         | task | role | verdict | candidate | baseline | cand acc (95% CI) | base acc (95% CI) | Δacc (95% CI) | inf energy ratio (95% CI) | activity sparsity |\n\
         |---|---|---|---|---|---:|---:|---:|---:|---:|\n",
        if quick { "PILOT" } else { "scientific" },
        config.hash_string(),
        overall_verdict,
        energy_model.name,
        energy_model.pj_per_ac,
        energy_model.pj_per_mac,
        ENERGY_PROXY_DISCLOSURE,
        logger.lines().len(),
    );

    for task in &tasks {
        let r = &task.result;
        let role = if task.spec.diagnostic_control_only {
            "diagnostic-control"
        } else {
            "pareto-gate"
        };
        markdown.push_str(&format!(
            "| `{}` | {} | **{}** | {} | {} | {:.4} [{:.4}, {:.4}] | {:.4} [{:.4}, {:.4}] | {:+.4} [{:+.4}, {:+.4}] | {:.4} [{:.4}, {:.4}] | {:.4} |\n",
            r.task_name,
            role,
            r.verdict.as_str(),
            task.candidate_label,
            task.baseline_label,
            r.candidate_accuracy.mean,
            r.candidate_accuracy.lower_95,
            r.candidate_accuracy.upper_95,
            r.baseline_accuracy.mean,
            r.baseline_accuracy.lower_95,
            r.baseline_accuracy.upper_95,
            r.accuracy_delta.mean,
            r.accuracy_delta.lower_95,
            r.accuracy_delta.upper_95,
            r.inference_energy_ratio.mean,
            r.inference_energy_ratio.lower_95,
            r.inference_energy_ratio.upper_95,
            r.mean_activity_sparsity,
        ));
    }

    markdown.push_str(
        "\n## Gate G5 OpLedger & 45 nm energy proxy breakdown (per-seed means)\n\n\
         | task | arm | train AC | train MAC | inf AC | inf MAC | train proxy (pJ) | inf proxy (pJ) | wall (s) | peak RSS (bytes) |\n\
         |---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    for task in &tasks {
        let c_tr = task.mean_candidate_train();
        let c_in = task.mean_candidate_inference();
        let b_tr = task.mean_baseline_train();
        let b_in = task.mean_baseline_inference();
        let r = &task.result;
        markdown.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {:.1} | {:.1} | {:.6} | {:.0} |\n\
             | `{}` | {} | {} | {} | {} | {} | {:.1} | {:.1} | {:.6} | {:.0} |\n",
            r.task_name,
            task.candidate_label,
            c_tr.ac_ops,
            c_tr.mac_ops,
            c_in.ac_ops,
            c_in.mac_ops,
            r.mean_candidate_train_pj,
            r.mean_candidate_inference_pj,
            r.candidate_wall_secs.mean,
            r.candidate_peak_rss_bytes.mean,
            r.task_name,
            task.baseline_label,
            b_tr.ac_ops,
            b_tr.mac_ops,
            b_in.ac_ops,
            b_in.mac_ops,
            r.mean_baseline_train_pj,
            r.mean_baseline_inference_pj,
            r.baseline_wall_secs.mean,
            r.baseline_peak_rss_bytes.mean,
        ));
    }

    markdown.push_str(
        "\n## Horowitz 45 nm precision sensitivity (FP32 / FP16 / INT8)\n\n\
         | task | profile | precision | cand inf (pJ) | base inf (pJ) | inf ratio (95% CI) | ratio < bar |\n\
         |---|---|---|---:|---:|---:|---|\n",
    );
    for task in &tasks {
        for s in &task.result.sensitivity {
            markdown.push_str(&format!(
                "| `{}` | `{}` | {} | {:.1} | {:.1} | {:.4} [{:.4}, {:.4}] | {} |\n",
                task.result.task_name,
                s.profile_name,
                s.precision,
                s.candidate_inference_pj_mean,
                s.baseline_inference_pj_mean,
                s.inference_energy_ratio.mean,
                s.inference_energy_ratio.lower_95,
                s.inference_energy_ratio.upper_95,
                s.energy_ratio_pass,
            ));
        }
    }

    markdown.push_str(&format!(
        "\n## U18 partitioned delta engine (F1 adaptive)\n\n\
         | parity with sequential | graph cut edges | sequential seconds | adaptive partitioned seconds | always-rayon seconds |\n\
         |---|---:|---:|---:|---:|\n\
         | {} | {} | {:.6} | {:.6} | {:.6} |\n\n\
         Parallel threshold: `PARALLEL_CELL_THRESHOLD={}` distinct cells/tick.\n\n\
         ## U19 reset-aware scan training (F1 barriers)\n\n\
         | scanned steps | reset-free segments | sequential reset barriers | mean seg len | max seg len | barrier fraction | scan headroom | wall seconds |\n\
         |---:|---:|---:|---:|---:|---:|---:|---:|\n\
         | {} | {} | {} | {:.2} | {} | {:.6} | {:.6} | {:.6} |\n\n\
         ## U20 C1 diagnostic control disclosure\n\n\
         | condition | accuracy | modeled work/accuracy | wall seconds | peak RSS bytes |\n\
         |---|---:|---:|---:|---:|\n\
         | local assembly | {:.4} | {:.4} | {:.6} | {} |\n\
         | dense local | {:.4} | {:.4} | {:.6} | {} |\n\
         | dense parameter-matched | {} | {} | {} | {} |\n\n\
         ## F5 activity≠compute accounting (C1)\n\n\
         | condition | activity sparsity | event_work | naive_activity_work (N×a) | work_vs_activity_ratio | source_spikes | synaptic_deliveries |\n\
         |---|---:|---:|---:|---:|---:|---:|\n\
         | local assembly | {:.4} | {:.1} | {:.1} | {:.2} | {} | {} |\n\
         | dense local | {:.4} | {:.1} | {:.1} | {:.2} | {} | {} |\n\
         | dense parameter-matched | {} | {} | {} | {} | {} | {} |\n\n\
         **Disclosure:** {}\n",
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
        report.summary.mean_local,
        local.work_per_accuracy,
        local.wall_secs,
        local.peak_rss_bytes,
        report.summary.mean_dense,
        dense.work_per_accuracy,
        dense.wall_secs,
        dense.peak_rss_bytes,
        matched_accuracy
            .map(|accuracy| format!("{accuracy:.4}"))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| format!("{:.4}", b.work_per_accuracy))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| format!("{:.6}", b.wall_secs))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .map(|b| b.peak_rss_bytes.to_string())
            .unwrap_or_else(|| "not-run".into()),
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
        ENERGY_PROXY_DISCLOSURE,
    ));

    if let Some(parent) = out.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(error) = fs::write(&out, &markdown) {
        eprintln!("failed to write {}: {error}", out.display());
        return ExitCode::from(1);
    }

    let json_report = render_pareto_json(
        if quick { "PILOT" } else { "scientific" },
        &config.hash_string(),
        overall_verdict,
        &energy_model,
        logger.lines().len(),
        &tasks,
    );
    if let Some(parent) = json_out.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(error) = fs::write(&json_out, &json_report) {
        eprintln!("failed to write {}: {error}", json_out.display());
        return ExitCode::from(1);
    }

    let systems_note = format!(
        "# Engine F1 / F5 systems (P2 engineering)\n\n\
         **Non-claims:** engineering measurement only — not biology, not a G2/G4 reopen, \
         not a hardware energy claim. Operation-weighted 45 nm CMOS values are modeled proxies.\n\n\
         - schedule: {}\n\
         - companion U18–U20 note: `{}`\n\
         - companion JSON report: `{}`\n\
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
         | dense-local | {:.4} | {:.1} | {:.1} | {:.2} |\n",
        if quick { "PILOT" } else { "scientific" },
        out.display(),
        json_out.display(),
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
    for task in &tasks {
        println!(
            "G5 task {}: {} (cand_acc={:.4}, base_acc={:.4}, inf_energy_ratio={:.4})",
            task.result.task_name,
            task.result.verdict.as_str(),
            task.result.candidate_accuracy.mean,
            task.result.baseline_accuracy.mean,
            task.result.inference_energy_ratio.mean,
        );
    }
    println!("G5 overall verdict: {overall_verdict}");
    println!("results note: {}", out.display());
    println!("JSON report: {}", json_out.display());
    println!("F1/F5 systems note: {}", f1f5_out.display());
    ExitCode::SUCCESS
}

fn build_c1_diagnostic_task(
    report: &binn_lab::C1Report,
    local: &binn_lab::BudgetDisclosure,
    baseline: &binn_lab::BudgetDisclosure,
    energy_model: &EnergyModel,
    logger: &mut StructuredLogger,
) -> TaskEvaluation {
    let spec = ParetoGateConfig {
        task_name: "c1_diagnostic_control".into(),
        chance_accuracy: 0.50,
        min_non_chance_accuracy: 0.65,
        max_accuracy_loss: 0.05,
        max_inference_energy_ratio: 1.0,
        min_seeds: 5,
        diagnostic_control_only: true,
    };
    let mut observations = Vec::with_capacity(report.seeds.len());
    for seed_res in &report.seeds {
        let base_acc = f64::from(seed_res.dense_matched.unwrap_or(seed_res.dense_local));
        let cand_acc = f64::from(seed_res.local_assembly);
        let sparsity = seed_res.activity_sparsity.clamp(0.0, 1.0);
        let mut log = RunLog::new(&report.config_hash, seed_res.seed, "g5-c1-diagnostic")
            .with_activity_sparsity(sparsity);
        log.accuracy = seed_res.local_assembly;
        log.note = "diagnostic_control_only".into();
        logger
            .emit_results(&log)
            .expect("GC7: activity_sparsity must be recorded");
        observations.push(ParetoSeedObservation {
            seed: seed_res.seed,
            candidate_accuracy: cand_acc,
            baseline_accuracy: base_acc,
            candidate_ledger: local.op_ledger,
            baseline_ledger: baseline.op_ledger,
            candidate_params: local.n_params,
            baseline_params: baseline.n_params,
            candidate_wall_secs: local.wall_secs,
            baseline_wall_secs: baseline.wall_secs,
            candidate_peak_rss_bytes: local.peak_rss_bytes,
            baseline_peak_rss_bytes: baseline.peak_rss_bytes,
            activity_sparsity: sparsity,
        });
    }
    let result = ParetoGateEvaluator::evaluate(&spec, &observations, energy_model);
    TaskEvaluation {
        spec,
        candidate_label: "local-assembly",
        baseline_label: "dense-matched/local",
        observations,
        result,
    }
}

fn run_temporal_coincidence_task(
    quick: bool,
    n_seeds: usize,
    energy_model: &EnergyModel,
    logger: &mut StructuredLogger,
) -> TaskEvaluation {
    let spec = ParetoGateConfig {
        task_name: "temporal_coincidence_non_chance".into(),
        chance_accuracy: 0.50,
        min_non_chance_accuracy: 0.65,
        max_accuracy_loss: 0.05,
        max_inference_energy_ratio: 1.0,
        min_seeds: if quick { 3 } else { 5 },
        diagnostic_control_only: false,
    };
    let mut cfg = Config::c1_quick();
    cfg.n_train = if quick { 48 } else { 96 };
    cfg.n_test = if quick { 24 } else { 48 };
    let epochs = if quick { 40 } else { 80 };
    // Parameter-matched: EpropReference(H=16) has 16*2 + 16 + 1 = 49 params;
    // SurrogateLifReference(H=6) has 6*2 + 6*6 + 6 + 1 = 55 params.
    let h_cand = 16usize;
    let h_base = 6usize;
    let cand_params = h_cand * 2 + h_cand + 1;
    let base_params = h_base * 2 + h_base * h_base + h_base + 1;

    let mut observations = Vec::with_capacity(n_seeds);
    for i in 0..n_seeds {
        let seed = 7000 + i as u64;
        let split = freeze_trials(&cfg, seed);
        let train = samples_to_gradient_examples(&split.train);
        let test = samples_to_gradient_examples(&split.test);

        let rss0 = peak_rss_bytes();
        let t0 = Instant::now();
        let mut cand = EpropReference::new(h_cand, 0.08, DEFAULT_EPROP_BETA, seed);
        let cand_rep = cand.train_and_evaluate(epochs, &train, &test);
        let cand_wall = t0.elapsed().as_secs_f64();
        let cand_rss = peak_rss_bytes().max(rss0);
        let cand_ledger = cand.op_ledger();

        let rss1 = peak_rss_bytes();
        let t1 = Instant::now();
        let mut base = SurrogateLifReference::new(h_base, 0.05, DEFAULT_SURROGATE_BETA, seed);
        let base_rep = base.train_and_evaluate(epochs, &train, &test);
        let base_wall = t1.elapsed().as_secs_f64();
        let base_rss = peak_rss_bytes().max(rss1);
        let base_ledger = base.op_ledger();

        let sparsity = if cand_ledger.inference.cell_updates > 0 {
            (cand_ledger.inference.routing_events as f32
                / cand_ledger.inference.cell_updates as f32)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut cand_log = RunLog::new("g5-temporal-coincidence", seed, "eprop-reference")
            .with_activity_sparsity(sparsity);
        cand_log.accuracy = cand_rep.accuracy;
        logger
            .emit_results(&cand_log)
            .expect("GC7: activity_sparsity must be recorded");

        let base_sparsity = if base_ledger.inference.cell_updates > 0 {
            (base_ledger.inference.routing_events as f32
                / base_ledger.inference.cell_updates as f32)
                .clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mut base_log = RunLog::new("g5-temporal-coincidence", seed, "surrogate-lif-bptt")
            .with_activity_sparsity(base_sparsity);
        base_log.accuracy = base_rep.accuracy;
        logger
            .emit_results(&base_log)
            .expect("GC7: activity_sparsity must be recorded");

        observations.push(ParetoSeedObservation {
            seed,
            candidate_accuracy: f64::from(cand_rep.accuracy),
            baseline_accuracy: f64::from(base_rep.accuracy),
            candidate_ledger: cand_ledger,
            baseline_ledger: base_ledger,
            candidate_params: cand_params,
            baseline_params: base_params,
            candidate_wall_secs: cand_wall,
            baseline_wall_secs: base_wall,
            candidate_peak_rss_bytes: cand_rss,
            baseline_peak_rss_bytes: base_rss,
            activity_sparsity: sparsity,
        });
    }

    let result = ParetoGateEvaluator::evaluate(&spec, &observations, energy_model);
    TaskEvaluation {
        spec,
        candidate_label: "eprop-reference",
        baseline_label: "surrogate-lif-bptt",
        observations,
        result,
    }
}

fn run_shd_fixture_task(
    quick: bool,
    n_seeds: usize,
    energy_model: &EnergyModel,
    logger: &mut StructuredLogger,
) -> TaskEvaluation {
    let n_in = 16usize;
    let t_steps = 12usize;
    let n_classes = 4usize;
    let n_hidden = if quick { 24 } else { 32 };
    let n_train = if quick { 64 } else { 96 };
    let n_test = if quick { 32 } else { 48 };
    let epochs = if quick { 15 } else { 25 };
    let n_params = n_hidden * n_in + n_classes * n_hidden;

    let spec = ParetoGateConfig {
        task_name: "shd_fixture_non_chance".into(),
        chance_accuracy: 1.0 / n_classes as f64,
        min_non_chance_accuracy: 0.55,
        max_accuracy_loss: 0.05,
        max_inference_energy_ratio: 1.0,
        min_seeds: if quick { 3 } else { 5 },
        diagnostic_control_only: false,
    };

    let cfg = ShdTrainConfig {
        hidden: n_hidden,
        n_classes,
        lr: 0.06,
        beta: 4.0,
        epochs,
    };

    let mut observations = Vec::with_capacity(n_seeds);
    for i in 0..n_seeds {
        let seed = 9000 + i as u64;
        let split = synthesize_fixture(n_in, t_steps, n_classes, n_train, n_test, seed);
        let train: Vec<ShdExample> = split
            .train
            .iter()
            .map(|s| ShdExample {
                n_in,
                t: t_steps,
                frames: s.frames.clone(),
                label: s.label,
            })
            .collect();
        let test: Vec<ShdExample> = split
            .test
            .iter()
            .map(|s| ShdExample {
                n_in,
                t: t_steps,
                frames: s.frames.clone(),
                label: s.label,
            })
            .collect();

        let rss0 = peak_rss_bytes();
        let t0 = Instant::now();
        let mut cand = ShdEpropCeiling::new(&train[0], cfg, seed);
        let cand_rep = cand.train_and_evaluate(cfg.epochs, &train, &test);
        let cand_wall = t0.elapsed().as_secs_f64();
        let cand_rss = peak_rss_bytes().max(rss0);
        let cand_ledger = cand.op_ledger();

        let rss1 = peak_rss_bytes();
        let t1 = Instant::now();
        let mut base = ShdSuperSpikeCeiling::new(&train[0], cfg, seed);
        let base_rep = base.train_and_evaluate(cfg.epochs, &train, &test);
        let base_wall = t1.elapsed().as_secs_f64();
        let base_rss = peak_rss_bytes().max(rss1);
        let base_ledger = base.op_ledger();

        let sparsity = if cand_ledger.inference.cell_updates > 0 {
            (cand_ledger.inference.routing_events as f32
                / cand_ledger.inference.cell_updates as f32)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut cand_log = RunLog::new("g5-shd-fixture", seed, "shd-eprop-ceiling")
            .with_activity_sparsity(sparsity);
        cand_log.accuracy = cand_rep.accuracy;
        logger
            .emit_results(&cand_log)
            .expect("GC7: activity_sparsity must be recorded");

        let base_sparsity = if base_ledger.inference.cell_updates > 0 {
            (base_ledger.inference.routing_events as f32
                / base_ledger.inference.cell_updates as f32)
                .clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mut base_log = RunLog::new("g5-shd-fixture", seed, "shd-superspike-bptt")
            .with_activity_sparsity(base_sparsity);
        base_log.accuracy = base_rep.accuracy;
        logger
            .emit_results(&base_log)
            .expect("GC7: activity_sparsity must be recorded");

        observations.push(ParetoSeedObservation {
            seed,
            candidate_accuracy: f64::from(cand_rep.accuracy),
            baseline_accuracy: f64::from(base_rep.accuracy),
            candidate_ledger: cand_ledger,
            baseline_ledger: base_ledger,
            candidate_params: n_params,
            baseline_params: n_params,
            candidate_wall_secs: cand_wall,
            baseline_wall_secs: base_wall,
            candidate_peak_rss_bytes: cand_rss,
            baseline_peak_rss_bytes: base_rss,
            activity_sparsity: sparsity,
        });
    }

    let result = ParetoGateEvaluator::evaluate(&spec, &observations, energy_model);
    TaskEvaluation {
        spec,
        candidate_label: "shd-eprop-ceiling",
        baseline_label: "shd-superspike-bptt",
        observations,
        result,
    }
}

fn json_ci(ci: &binn_data::ConfidenceInterval) -> String {
    format!(
        "{{\"mean\":{:.6},\"lower_95\":{:.6},\"upper_95\":{:.6},\"n\":{}}}",
        ci.mean, ci.lower_95, ci.upper_95, ci.n
    )
}

fn json_bucket(b: &OpBucket) -> String {
    format!(
        "{{\"ac_ops\":{},\"mac_ops\":{},\"routing_events\":{},\"cell_updates\":{},\"plasticity_updates\":{}}}",
        b.ac_ops, b.mac_ops, b.routing_events, b.cell_updates, b.plasticity_updates
    )
}

fn render_pareto_json(
    schedule: &str,
    c1_config_hash: &str,
    overall_verdict: &str,
    model: &EnergyModel,
    gc7_records: usize,
    tasks: &[TaskEvaluation],
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"schema\": \"binn-g5-pareto-v1\",\n");
    out.push_str(&format!("  \"schedule\": \"{schedule}\",\n"));
    out.push_str(&format!("  \"c1_config_hash\": \"{c1_config_hash}\",\n"));
    out.push_str(&format!("  \"overall_verdict\": \"{overall_verdict}\",\n"));
    out.push_str(&format!(
        "  \"energy_model\": {{\"name\": \"{}\", \"precision\": \"{}\", \"pj_per_ac\": {:.6}, \"pj_per_mac\": {:.6}}},\n",
        model.name, model.precision, model.pj_per_ac, model.pj_per_mac
    ));
    out.push_str(&format!(
        "  \"proxy_disclosure\": \"{}\",\n",
        ENERGY_PROXY_DISCLOSURE.replace('"', "\\\"")
    ));
    out.push_str(&format!("  \"gc7_emitted_records\": {gc7_records},\n"));
    out.push_str("  \"tasks\": [\n");
    for (idx, task) in tasks.iter().enumerate() {
        let r = &task.result;
        let c_tr = task.mean_candidate_train();
        let c_in = task.mean_candidate_inference();
        let b_tr = task.mean_baseline_train();
        let b_in = task.mean_baseline_inference();
        let sens_items: Vec<String> = r
            .sensitivity
            .iter()
            .map(|s| {
                format!(
                    "{{\"profile\":\"{}\",\"precision\":\"{}\",\"candidate_inference_pj\":{:.6},\"baseline_inference_pj\":{:.6},\"inference_energy_ratio\":{},\"energy_ratio_pass\":{}}}",
                    s.profile_name,
                    s.precision,
                    s.candidate_inference_pj_mean,
                    s.baseline_inference_pj_mean,
                    json_ci(&s.inference_energy_ratio),
                    s.energy_ratio_pass
                )
            })
            .collect();
        out.push_str(&format!(
            "    {{\n\
             \x20     \"task_name\": \"{}\",\n\
             \x20     \"diagnostic_control_only\": {},\n\
             \x20     \"verdict\": \"{}\",\n\
             \x20     \"candidate_label\": \"{}\",\n\
             \x20     \"baseline_label\": \"{}\",\n\
             \x20     \"candidate_accuracy\": {},\n\
             \x20     \"baseline_accuracy\": {},\n\
             \x20     \"accuracy_delta\": {},\n\
             \x20     \"inference_energy_ratio\": {},\n\
             \x20     \"activity_sparsity\": {:.6},\n\
             \x20     \"candidate_wall_secs\": {},\n\
             \x20     \"baseline_wall_secs\": {},\n\
             \x20     \"candidate_peak_rss_bytes\": {},\n\
             \x20     \"baseline_peak_rss_bytes\": {},\n\
             \x20     \"candidate_mean_op_ledger\": {{\"train\": {}, \"inference\": {}}},\n\
             \x20     \"baseline_mean_op_ledger\": {{\"train\": {}, \"inference\": {}}},\n\
             \x20     \"energy_proxy_45nm_pj\": {{\"candidate_train_pj\": {:.6}, \"candidate_inference_pj\": {:.6}, \"baseline_train_pj\": {:.6}, \"baseline_inference_pj\": {:.6}}},\n\
             \x20     \"sensitivity\": [{}]\n\
             \x20   }}{}\n",
            r.task_name,
            task.spec.diagnostic_control_only,
            r.verdict.as_str(),
            task.candidate_label,
            task.baseline_label,
            json_ci(&r.candidate_accuracy),
            json_ci(&r.baseline_accuracy),
            json_ci(&r.accuracy_delta),
            json_ci(&r.inference_energy_ratio),
            r.mean_activity_sparsity,
            json_ci(&r.candidate_wall_secs),
            json_ci(&r.baseline_wall_secs),
            json_ci(&r.candidate_peak_rss_bytes),
            json_ci(&r.baseline_peak_rss_bytes),
            json_bucket(&c_tr),
            json_bucket(&c_in),
            json_bucket(&b_tr),
            json_bucket(&b_in),
            r.mean_candidate_train_pj,
            r.mean_candidate_inference_pj,
            r.mean_baseline_train_pj,
            r.mean_baseline_inference_pj,
            sens_items.join(", "),
            if idx + 1 < tasks.len() { "," } else { "" },
        ));
    }
    out.push_str("  ]\n}\n");
    out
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
    let conn = Csr::from_adjacency(&(0..n_cells).map(|_| Vec::<u32>::new()).collect::<Vec<_>>());
    let weights: Vec<f32> = Vec::new();
    let mut sequential = Engine::with_cells(n_cells);
    sequential.set_connectivity(conn.clone(), weights.clone());
    let mut partitioned = Engine::with_cells(n_cells);
    partitioned.set_connectivity(conn.clone(), weights.clone());
    let mut always_par = Engine::with_cells(n_cells);
    always_par.set_connectivity(conn.clone(), weights);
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
    let start = Instant::now();
    let (always_spikes, _) = always_par.step_until_partitioned_threshold(until, &plan, 1);
    let always_par_secs = start.elapsed().as_secs_f64();
    assert_eq!(
        always_spikes, seq_spikes,
        "always-rayon path must preserve sequential observables"
    );

    (
        seq_spikes == par_spikes && sequential.op_ledger() == partitioned.op_ledger(),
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
fn write_polars_summary(
    path: &std::path::Path,
    sequential_secs: f64,
    partitioned_secs: f64,
    always_par_secs: f64,
    profile: &ParallelismProfile,
    scan: &binn_learn::ScanTrainingTrace,
    local_f5: &binn_data::ActivityComputeAccount,
    dense_f5: &binn_data::ActivityComputeAccount,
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
    fn pareto_json_is_well_formed_and_contains_required_fields() {
        let mut logger = StructuredLogger::new();
        let model = EnergyModel::horowitz_45nm_fp32();
        let task = run_shd_fixture_task(true, 2, &model, &mut logger);
        assert_eq!(logger.lines().len(), 4);
        let json = render_pareto_json("PILOT", "c1-test", "PILOT", &model, 4, &[task]);
        assert!(json.contains("\"schema\": \"binn-g5-pareto-v1\""));
        assert!(json.contains("\"shd_fixture_non_chance\""));
        assert!(json.contains("\"energy_proxy_45nm_pj\""));
        assert!(json.contains("\"candidate_mean_op_ledger\""));
        assert!(json.contains("\"activity_sparsity\""));
        assert!(json.contains("\"sensitivity\""));
    }

    #[test]
    fn mean_bucket_averages_counters() {
        let a = OpBucket {
            ac_ops: 10,
            mac_ops: 20,
            routing_events: 4,
            cell_updates: 8,
            plasticity_updates: 2,
        };
        let b = OpBucket {
            ac_ops: 30,
            mac_ops: 40,
            routing_events: 6,
            cell_updates: 12,
            plasticity_updates: 4,
        };
        let m = mean_bucket([a, b].iter());
        assert_eq!(m.ac_ops, 20);
        assert_eq!(m.mac_ops, 30);
        assert_eq!(m.routing_events, 5);
        assert_eq!(m.cell_updates, 10);
        assert_eq!(m.plasticity_updates, 3);
    }

    #[test]
    fn empty_ledger_json_bucket_renders_zeros() {
        let l = OpLedger::new();
        let s = json_bucket(&l.inference);
        assert!(s.contains("\"ac_ops\":0"));
        assert!(s.contains("\"mac_ops\":0"));
    }
}
