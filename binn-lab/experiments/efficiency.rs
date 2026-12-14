//! U18-U20 / Gate G5 efficiency harness + P2 Engine F1/F5 systems.
//!
//! Reports deterministic partitioned-engine parity, reset-aware scan timing /
//! barrier headroom (F1), and C1 sparse-vs-dense work-per-accuracy with
//! activity≠compute accounting (F5). It never calls the modeled work proxy
//! "energy". Does **not** reopen G2/G4.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use binn_core::Csr;
use binn_data::{Metrics, WorkCosts, WorkCounters};
use binn_engine::{Engine, ParallelismProfile, PartitionPlan, PARALLEL_CELL_THRESHOLD};
use binn_lab::{
    BudgetDisclosure, C1Report, ConditionLabel, Config, GateCheck, GateG2Verdict, GateVerdict,
    NegativeControlCheck, ReadoutAudit, Runner, StatisticalGate, StatisticalGateReport,
    StudentTInterval,
};
use binn_learn::forward_scan_training;

/// Preregistered accuracy non-inferiority margin for Gate G5 (`local - matched >= -margin`).
const G5_NON_INFERIORITY_MARGIN: f64 = 0.02;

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
    let local_budgets = budgets_for(&report.budgets, ConditionLabel::LocalAssembly);
    let dense_budgets = budgets_for(&report.budgets, ConditionLabel::DenseLocal);
    let matched_budgets = budgets_for(&report.budgets, ConditionLabel::DenseMatched);
    let local = aggregate_budgets(&local_budgets).expect("local-assembly budgets");
    let dense = aggregate_budgets(&dense_budgets).expect("dense-local budgets");
    let matched = aggregate_budgets(&matched_budgets);
    let matched_values: Vec<f32> = report
        .seeds
        .iter()
        .filter_map(|seed| seed.dense_matched)
        .collect();
    let matched_accuracy = (!matched_values.is_empty())
        .then(|| matched_values.iter().sum::<f32>() / matched_values.len() as f32);

    let gate_report = evaluate_g5_gate(&report, quick);
    let g5_verdict = gate_report.verdict;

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
    let matched_sparsity_vals: Vec<f32> = report
        .seeds
        .iter()
        .filter_map(|s| s.dense_matched_activity_sparsity)
        .collect();
    let matched_sparsity = (!matched_sparsity_vals.is_empty())
        .then(|| matched_sparsity_vals.iter().sum::<f32>() / matched_sparsity_vals.len() as f32);
    let matched_f5 = matched.as_ref().map(|b| {
        Metrics::activity_compute_account(
            b.work,
            WorkCosts::unit(),
            b.n_cells,
            matched_sparsity.unwrap_or(dense_sparsity),
        )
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

    let gate_summary_md = gate_report.render_markdown_summary();
    let markdown = format!(
        "# U18-U20 / Gate G5 — throughput and efficiency\n\n\
         **Exploratory post-G2 override.** Historical protocol-v2 Gate G2 FAIL (`c1-118207fbc3eaba53`) \
         remains preserved; this run uses C1 protocol v{}.\n\n\
         - schedule: {}\n\
         - C1 config hash: `{}`\n\
         - upstream G2 verdict: **{}**\n\
         - G5 verdict: **{}**\n\
         - seeds aggregated: {}\n\
         - activity sparsity (local): {:.4}\n\
         - local accuracy: {:.4}\n\
         - parameter-matched dense accuracy: {}\n\n\
         {}\
         ## U18 partitioned delta engine (F1 adaptive)\n\n\
         | parity with sequential | graph cut edges | sequential seconds | adaptive partitioned seconds | always-rayon seconds |\n\
         |---|---:|---:|---:|---:|\n\
         | {} | {} | {:.6} | {:.6} | {:.6} |\n\n\
         Parallel threshold: `PARALLEL_CELL_THRESHOLD={}` distinct cells/tick.\n\n\
         ## U19 reset-aware scan training (F1 barriers)\n\n\
         | scanned steps | reset-free segments | sequential reset barriers | mean seg len | max seg len | barrier fraction | scan headroom | wall seconds |\n\
         |---:|---:|---:|---:|---:|---:|---:|---:|\n\
         | {} | {} | {} | {:.2} | {} | {:.6} | {:.6} | {:.6} |\n\n\
         ## U20 measured work disclosure (aggregated across all {} seeds)\n\n\
         | condition | accuracy | mean modeled work/accuracy | mean wall seconds | max peak RSS bytes |\n\
         |---|---:|---:|---:|---:|\n\
         | local assembly | {:.4} | {:.4} | {:.6} | {} |\n\
         | dense local | {:.4} | {:.4} | {:.6} | {} |\n\
         | dense parameter-matched | {} | {} | {} | {} |\n\n\
         ## F5 activity≠compute accounting (mean per-seed counters)\n\n\
         | condition | activity sparsity | event_work | naive_activity_work (N×a) | work_vs_activity_ratio | source_spikes | synaptic_deliveries |\n\
         |---|---:|---:|---:|---:|---:|---:|\n\
         | local assembly | {:.4} | {:.1} | {:.1} | {:.2} | {} | {} |\n\
         | dense local | {:.4} | {:.1} | {:.1} | {:.2} | {} | {} |\n\
         | dense parameter-matched | {} | {} | {} | {} | {} | {} |\n\n\
         Modeled work uses disjoint source-spike, delivery, cell-update, and \
         plasticity-update counters. It is a work proxy, **not hardware energy**. \
         Gate G5 requires upstream Gate G2 PASS, paired 95% Student-t accuracy \
         non-inferiority (margin {:.2}), paired 95% Student-t work/accuracy \
         superiority, and non-degenerate readout audits. \
         F5 ratio ≫ 1 means sparse activity understates event/queue work.\n",
        config.protocol_version(),
        if quick { "PILOT" } else { "scientific" },
        config.hash_string(),
        report.verdict.as_str(),
        g5_verdict.as_str(),
        report.seeds.len(),
        report.mean_activity_sparsity,
        report.summary.mean_local,
        matched_accuracy
            .map(|accuracy| format!("{accuracy:.4}"))
            .unwrap_or_else(|| "not-run".into()),
        gate_summary_md,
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
        report.seeds.len(),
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
            .as_ref()
            .map(|b| format!("{:.4}", b.work_per_accuracy))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .as_ref()
            .map(|b| format!("{:.6}", b.wall_secs))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .as_ref()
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
        matched_sparsity
            .map(|s| format!("{s:.4}"))
            .unwrap_or_else(|| "not-run".into()),
        matched_f5
            .as_ref()
            .map(|a| format!("{:.1}", a.event_work))
            .unwrap_or_else(|| "not-run".into()),
        matched_f5
            .as_ref()
            .map(|a| format!("{:.1}", a.naive_activity_work))
            .unwrap_or_else(|| "not-run".into()),
        matched_f5
            .as_ref()
            .map(|a| format!("{:.2}", a.work_vs_activity_ratio))
            .unwrap_or_else(|| "not-run".into()),
        matched
            .as_ref()
            .map(|b| b.work.source_spikes.to_string())
            .unwrap_or_else(|| "not-run".into()),
        matched
            .as_ref()
            .map(|b| b.work.synaptic_deliveries.to_string())
            .unwrap_or_else(|| "not-run".into()),
        G5_NON_INFERIORITY_MARGIN,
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
         - G5 FAIL / G2 FAIL stand; this note does not reinterpret kill gates.\n",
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
    println!("G5 verdict: {}", g5_verdict.as_str());
    println!("results note: {}", out.display());
    println!("F1/F5 systems note: {}", f1f5_out.display());
    ExitCode::SUCCESS
}

/// Collect all per-seed budgets for `label` (never just seed 0).
fn budgets_for(
    budgets: &[(ConditionLabel, BudgetDisclosure)],
    label: ConditionLabel,
) -> Vec<&BudgetDisclosure> {
    budgets
        .iter()
        .filter(|(candidate, _)| *candidate == label)
        .map(|(_, budget)| budget)
        .collect()
}

/// Aggregate per-seed budgets into a multi-seed summary disclosure.
fn aggregate_budgets(budgets: &[&BudgetDisclosure]) -> Option<BudgetDisclosure> {
    if budgets.is_empty() {
        return None;
    }
    let n = budgets.len() as u64;
    let n_f = budgets.len() as f64;
    let n_cells = budgets[0].n_cells;
    let n_params = (budgets.iter().map(|b| b.n_params as u64).sum::<u64>() / n) as usize;
    let work = WorkCounters {
        source_spikes: budgets.iter().map(|b| b.work.source_spikes).sum::<u64>() / n,
        synaptic_deliveries: budgets
            .iter()
            .map(|b| b.work.synaptic_deliveries)
            .sum::<u64>()
            / n,
        cell_updates: budgets.iter().map(|b| b.work.cell_updates).sum::<u64>() / n,
        plasticity_updates: budgets
            .iter()
            .map(|b| b.work.plasticity_updates)
            .sum::<u64>()
            / n,
    };
    let wall_secs = budgets.iter().map(|b| b.wall_secs).sum::<f64>() / n_f;
    let peak_rss_bytes = budgets.iter().map(|b| b.peak_rss_bytes).max().unwrap_or(0);
    let work_per_accuracy = budgets.iter().map(|b| b.work_per_accuracy).sum::<f64>() / n_f;
    Some(BudgetDisclosure {
        n_cells,
        n_params,
        work,
        wall_secs,
        peak_rss_bytes,
        work_per_accuracy,
    })
}

/// Evaluate Gate G5 exclusively through [`StatisticalGate`].
fn evaluate_g5_gate(report: &C1Report, quick: bool) -> StatisticalGateReport {
    let is_pilot = quick || report.seeds.len() < report.required_scientific_n_seeds;
    let mut gate = StatisticalGate::new("G5", is_pilot);

    for (arm, audit) in &report.readout_audits {
        let audit_ref: &ReadoutAudit = audit;
        gate.add_readout_audit(arm.clone(), audit_ref.clone());
    }

    let local_budgets = budgets_for(&report.budgets, ConditionLabel::LocalAssembly);
    let matched_budgets = budgets_for(&report.budgets, ConditionLabel::DenseMatched);
    let dense_budgets = budgets_for(&report.budgets, ConditionLabel::DenseLocal);

    let local_accs: Vec<f64> = report
        .seeds
        .iter()
        .map(|s| s.local_assembly as f64)
        .collect();
    let matched_accs: Vec<f64> = report
        .seeds
        .iter()
        .filter_map(|s| s.dense_matched.map(|v| v as f64))
        .collect();

    let has_complete_matched = !matched_accs.is_empty()
        && matched_accs.len() == report.seeds.len()
        && matched_budgets.len() == local_budgets.len();

    // Harness checks.
    gate.add_harness_check(GateCheck {
        name: "upstream_g2_harness_valid".into(),
        interval: None,
        threshold: "G2 verdict != INVALID_HARNESS".into(),
        passed: report.verdict != GateG2Verdict::InvalidHarness,
        detail: format!("G2 verdict={}", report.verdict.as_str()),
    });
    gate.add_harness_check(GateCheck {
        name: "complete_multiseed_budgets".into(),
        interval: None,
        threshold: "all seeds have local & comparator budgets".into(),
        passed: local_budgets.len() == report.seeds.len() && (is_pilot || has_complete_matched),
        detail: format!(
            "seeds={}, local_budgets={}, matched_budgets={}",
            report.seeds.len(),
            local_budgets.len(),
            matched_budgets.len()
        ),
    });

    // Primary check 1: upstream Gate G2 must PASS.
    gate.add_primary_check(GateCheck {
        name: "upstream_gate_g2_pass".into(),
        interval: None,
        threshold: "GateG2Verdict::Pass".into(),
        passed: report.verdict == GateG2Verdict::Pass,
        detail: format!("upstream G2={}", report.verdict.as_str()),
    });

    // Primary check 2: paired accuracy non-inferiority (local - matched >= -margin).
    if has_complete_matched {
        gate.add_paired_non_inferiority(
            "accuracy_non_inferiority (local - dense_matched)",
            &local_accs,
            &matched_accs,
            G5_NON_INFERIORITY_MARGIN,
        );
    } else {
        let dense_accs: Vec<f64> = report.seeds.iter().map(|s| s.dense_local as f64).collect();
        let iv = StudentTInterval::from_paired(&local_accs, &dense_accs);
        gate.add_primary_check(GateCheck {
            name: "accuracy_non_inferiority (dense_matched missing)".into(),
            interval: Some(iv),
            threshold: format!("CI95_low >= -{G5_NON_INFERIORITY_MARGIN:.4}"),
            passed: false,
            detail: "parameter-matched dense arm not run".into(),
        });
    }

    // Primary check 3: paired work_per_accuracy superiority (comparator_wpa - local_wpa > 0).
    let local_wpa: Vec<f64> = local_budgets.iter().map(|b| b.work_per_accuracy).collect();
    let (comp_label, comp_wpa): (&str, Vec<f64>) = if has_complete_matched {
        (
            "dense_matched",
            matched_budgets
                .iter()
                .map(|b| b.work_per_accuracy)
                .collect(),
        )
    } else {
        (
            "dense_local",
            dense_budgets.iter().map(|b| b.work_per_accuracy).collect(),
        )
    };
    if local_wpa.len() == comp_wpa.len() && !local_wpa.is_empty() {
        gate.add_paired_superiority(
            format!("work_per_accuracy_superiority ({comp_label} - local)"),
            &comp_wpa,
            &local_wpa,
            0.0,
        );
    } else {
        gate.add_primary_check(GateCheck {
            name: "work_per_accuracy_superiority".into(),
            interval: None,
            threshold: "CI95_low > 0.0000".into(),
            passed: false,
            detail: "mismatched budget counts".into(),
        });
    }

    // Negative controls.
    let acc_minus_chance: Vec<f64> = local_accs.iter().map(|&a| a - 0.5).collect();
    let chance_iv = StudentTInterval::from_samples(&acc_minus_chance);
    gate.add_negative_control(NegativeControlCheck {
        name: "local_accuracy_minus_chance".into(),
        interval: chance_iv.clone(),
        threshold: "CI95_low > 0.0000".into(),
        passed: chance_iv.is_superior_gt(0.0),
        gating: true,
        detail: "blocks chance-level accuracy ties from passing G5".into(),
    });

    let f5_ratios: Vec<f64> = local_budgets
        .iter()
        .zip(report.seeds.iter())
        .map(|(b, s)| {
            Metrics::activity_compute_account(
                b.work,
                WorkCosts::unit(),
                b.n_cells,
                s.activity_sparsity,
            )
            .work_vs_activity_ratio
        })
        .collect();
    let f5_iv = StudentTInterval::from_samples(&f5_ratios);
    gate.add_negative_control(NegativeControlCheck {
        name: "f5_work_vs_activity_ratio".into(),
        interval: f5_iv.clone(),
        threshold: "diagnostic (> 1.0 confirms event overhead)".into(),
        passed: f5_iv.mean > 1.0,
        gating: false,
        detail: "activity != compute disclosure".into(),
    });

    let _ = GateVerdict::Pass;
    gate.evaluate()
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
    use binn_data::WorkCounters;
    use binn_lab::{PairedSummary, SeedResult, StimulusProbe};

    fn make_budget(work_per_accuracy: f64, wall_secs: f64) -> BudgetDisclosure {
        BudgetDisclosure {
            n_cells: 132,
            n_params: 1000,
            work: WorkCounters {
                source_spikes: 100,
                synaptic_deliveries: 500,
                cell_updates: 100,
                plasticity_updates: 50,
            },
            wall_secs,
            peak_rss_bytes: 1024,
            work_per_accuracy,
        }
    }

    fn make_g5_audit(constant: bool, dead: bool) -> ReadoutAudit {
        let labels: Vec<bool> = (0..60).map(|i| i % 2 == 0).collect();
        let preds: Vec<bool> = if constant {
            vec![false; 60]
        } else {
            labels.clone()
        };
        let mut probe = StimulusProbe::new();
        for i in 0..60 {
            if dead {
                probe.observe_f32(&[0.0, 0.0]);
            } else {
                probe.observe_f32(&[i as f32, (60 - i) as f32]);
            }
        }
        ReadoutAudit::new(&labels, &preds, Some(&probe))
    }

    fn make_g5_report(
        g2_verdict: GateG2Verdict,
        local_accs: &[f32],
        matched_accs: &[f32],
        local_budgets: &[BudgetDisclosure],
        matched_budgets: &[BudgetDisclosure],
        audits: Vec<(String, ReadoutAudit)>,
    ) -> C1Report {
        let n = local_accs.len();
        let seeds: Vec<SeedResult> = (0..n)
            .map(|i| SeedResult {
                seed: i as u64 + 1,
                local_assembly: local_accs[i],
                dense_local: 0.50,
                gradient_reference: 0.95,
                eligibility_reference: 0.70,
                activity_sparsity: 0.015,
                dense_activity_sparsity: 0.015,
                dense_matched: Some(matched_accs[i]),
                dense_matched_activity_sparsity: Some(0.015),
            })
            .collect();
        let mut budgets = Vec::new();
        for b in local_budgets {
            budgets.push((ConditionLabel::LocalAssembly, b.clone()));
        }
        for b in matched_budgets {
            budgets.push((ConditionLabel::DenseMatched, b.clone()));
        }
        C1Report {
            config_hash: "c1-test".into(),
            seeds,
            summary: PairedSummary {
                mean_local: 0.85,
                mean_dense: 0.50,
                mean_gradient_reference: 0.95,
                mean_eligibility_reference: 0.70,
                var_local: 0.0,
                var_dense: 0.0,
                var_gradient_reference: 0.0,
                var_eligibility_reference: 0.0,
                mean_gap_closed: 0.78,
                var_gap_closed: 0.0,
                gap_closed_lower_95: 0.70,
                mean_dist_to_dense: 0.35,
                n,
            },
            verdict: g2_verdict,
            positive_control_mean: 0.98,
            mean_activity_sparsity: 0.015,
            required_scientific_n_seeds: n,
            budgets,
            emitted: Vec::new(),
            plot_notes: Vec::new(),
            counterfactual: None,
            readout_audits: audits,
            gate_report: StatisticalGate::new("G2", false).evaluate(),
        }
    }

    #[test]
    fn g5_rejects_seed0_only_work_advantage() {
        let n = 10;
        let local_accs = vec![0.85f32; n];
        let matched_accs = vec![0.85f32; n];
        // Seed 0 has a huge work advantage (10 vs 1000), but seeds 1..9 are worse (1200 vs 1000).
        let mut local_budgets = vec![make_budget(10.0, 0.01)];
        local_budgets.extend((1..n).map(|_| make_budget(1200.0, 0.12)));
        let matched_budgets: Vec<BudgetDisclosure> =
            (0..n).map(|_| make_budget(1000.0, 0.10)).collect();
        let report = make_g5_report(
            GateG2Verdict::Pass,
            &local_accs,
            &matched_accs,
            &local_budgets,
            &matched_budgets,
            vec![("local-assembly".into(), make_g5_audit(false, false))],
        );

        let rep = evaluate_g5_gate(&report, false);
        assert_eq!(rep.verdict, GateVerdict::Fail);
    }

    #[test]
    fn g5_rejects_constant_dead_chance_and_non_pass_g2() {
        let n = 10;
        let local_accs = vec![0.85f32; n];
        let matched_accs = vec![0.85f32; n];
        let local_budgets: Vec<BudgetDisclosure> =
            (0..n).map(|_| make_budget(500.0, 0.05)).collect();
        let matched_budgets: Vec<BudgetDisclosure> =
            (0..n).map(|_| make_budget(1000.0, 0.10)).collect();
        let ok_audits = vec![("local-assembly".into(), make_g5_audit(false, false))];

        // 1. Healthy all-seed work advantage + accuracy non-inferiority + G2 Pass -> Pass.
        let r_pass = make_g5_report(
            GateG2Verdict::Pass,
            &local_accs,
            &matched_accs,
            &local_budgets,
            &matched_budgets,
            ok_audits.clone(),
        );
        assert_eq!(evaluate_g5_gate(&r_pass, false).verdict, GateVerdict::Pass);

        // 2. Non-Pass G2 (Fail) -> Fail (never Pass); InvalidHarness -> InvalidHarness.
        let r_g2_fail = make_g5_report(
            GateG2Verdict::Fail,
            &local_accs,
            &matched_accs,
            &local_budgets,
            &matched_budgets,
            ok_audits.clone(),
        );
        assert_eq!(
            evaluate_g5_gate(&r_g2_fail, false).verdict,
            GateVerdict::Fail
        );
        let r_g2_inv = make_g5_report(
            GateG2Verdict::InvalidHarness,
            &local_accs,
            &matched_accs,
            &local_budgets,
            &matched_budgets,
            ok_audits.clone(),
        );
        assert_eq!(
            evaluate_g5_gate(&r_g2_inv, false).verdict,
            GateVerdict::InvalidHarness
        );

        // 3. Constant predictor -> Degenerate (never Pass).
        let r_const = make_g5_report(
            GateG2Verdict::Pass,
            &local_accs,
            &matched_accs,
            &local_budgets,
            &matched_budgets,
            vec![("local-assembly".into(), make_g5_audit(true, false))],
        );
        assert_eq!(
            evaluate_g5_gate(&r_const, false).verdict,
            GateVerdict::Degenerate
        );

        // 4. Dead readout -> Degenerate (never Pass).
        let r_dead = make_g5_report(
            GateG2Verdict::Pass,
            &local_accs,
            &matched_accs,
            &local_budgets,
            &matched_budgets,
            vec![("local-assembly".into(), make_g5_audit(false, true))],
        );
        assert_eq!(
            evaluate_g5_gate(&r_dead, false).verdict,
            GateVerdict::Degenerate
        );

        // 5. Chance-level tie -> Fail (never Pass).
        let chance_accs = vec![0.50f32; n];
        let r_chance = make_g5_report(
            GateG2Verdict::Pass,
            &chance_accs,
            &chance_accs,
            &local_budgets,
            &matched_budgets,
            ok_audits,
        );
        assert_eq!(
            evaluate_g5_gate(&r_chance, false).verdict,
            GateVerdict::Fail
        );
    }
}
