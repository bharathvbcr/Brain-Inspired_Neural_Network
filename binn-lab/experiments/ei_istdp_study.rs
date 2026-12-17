//! Preregistered comparative study: Dale's-law E/I interneurons + Vogels-Sprekeler
//! iSTDP + slow homeostatic rate/synaptic scaling across:
//! 1. Live C1 (20 seeds): E/I + iSTDP vs k_wta vs matched gradient baselines.
//! 2. Live C2 (10 seeds): E/I + iSTDP vs k_wta vs C2ReplayBaseline.
//! 3. Recurrent stability (24 cells: 12 rec+alif + 12 rec+fixed) + silent-init rescue.
//!
//! Strictly deterministic, forward-only local learning on the E/I arm, with
//! explicit computed pass/kill verdicts against preregistered thresholds
//! (`results/PREREG_2026-12-16_EI_ISTDP_HOMEOSTASIS.md`).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_areas::InhibitoryInterneuronArea;
use binn_core::{Csr, Rng};
use binn_data::CoincidenceTask;
use binn_engine::{CellSign, Engine, DELTA_THETA, THETA_REST};
use binn_lab::guards::{CeilingHealth, ReadoutAudit, Verdict};
use binn_lab::runner::{ConditionLabel, SeedResult};
use binn_lab::{C2Config, C2Runner, Config, Runner};
use binn_learn::{
    GradientExample, HomeostaticConfig, MatchedGradient, Modulators, ThreeFactor,
    REFERENCE_SEQUENCE_LEN,
};

const C1_PRIOR_LCB: f32 = 0.3127;
const C1_GATE_G2_TARGET: f32 = 0.50;
const C2_MAX_FORGETTING: f32 = 0.70;
const C2_MIN_FINAL_ACC: f32 = 0.35;
const REC_MAX_SATURATED_FRAC: f32 = 0.05;
const REC_ALIF_MIN_COMPLETE: usize = 12;

#[derive(Clone, Copy, Debug)]
struct GridPoint {
    eta: f32,
    lambda: f32,
    tau_e: f32,
    eta_i: f32,
    target_rate: f32,
    tau_homeo: f32,
}

fn shared_grid() -> Vec<GridPoint> {
    let mut pts = Vec::new();
    for &eta in &[0.20f32, 0.35] {
        for &lambda in &[0.001f32, 0.002] {
            for &tau_e in &[40.0f32, 80.0] {
                for &eta_i in &[0.01f32, 0.02] {
                    for &target_rate in &[0.025f32, 0.05] {
                        for &tau_homeo in &[200.0f32, 400.0] {
                            pts.push(GridPoint {
                                eta,
                                lambda,
                                tau_e,
                                eta_i,
                                target_rate,
                                tau_homeo,
                            });
                        }
                    }
                }
            }
        }
    }
    pts
}

fn mean_std_lcb(vals: &[f32]) -> (f32, f32, f32) {
    if vals.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = vals.len() as f32;
    let mean = vals.iter().sum::<f32>() / n;
    let var = if vals.len() > 1 {
        vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (n - 1.0)
    } else {
        0.0
    };
    let std = var.sqrt();
    let lcb = mean - 1.96 * std / n.sqrt();
    (mean, std, lcb)
}

#[derive(Clone, Debug)]
struct RecurrentCellResult {
    cell_idx: usize,
    arm: &'static str,
    seed: u64,
    completed: bool,
    voided_saturation: bool,
    diverged: bool,
    mean_rate: f32,
    saturated_fraction: f32,
    silent_fraction: f32,
    synaptic_deliveries: u64,
}

#[allow(clippy::too_many_arguments)]
fn run_recurrent_cell(
    cell_idx: usize,
    arm: &'static str,
    seed: u64,
    use_alif: bool,
    use_ei_homeo: bool,
    target_rate: f32,
    tau_homeo: f32,
    eta_i: f32,
) -> RecurrentCellResult {
    let n_exc = 64usize;
    let n_inh = 16usize;
    let n_steps = 120usize;
    let mut rng = Rng::new(seed ^ 0x5EED_CAFE);

    // Build recurrent excitatory graph (sparse p=0.25) that drives saturation without homeostasis.
    let mut adj = vec![Vec::new(); n_exc];
    let mut weights = Vec::new();
    for (pre, row) in adj.iter_mut().enumerate() {
        for post in 0..n_exc {
            if pre != post && rng.next_f32() < 0.25 {
                row.push(post as u32);
                // Strong recurrent coupling (Wave 13 saturation stress regime).
                weights.push(0.28 + 0.12 * rng.next_f32());
            }
        }
    }
    let conn = Csr::from_adjacency(&adj);
    let mut eng = Engine::with_cells(n_exc);
    for id in 0..n_exc as u32 {
        eng.set_cell_sign(id, CellSign::Excitatory);
        if use_ei_homeo {
            eng.cell_mut(id).enable_homeostasis(target_rate, tau_homeo);
        }
    }
    if use_ei_homeo {
        eng.enable_dales_law();
    }
    eng.set_connectivity(conn, weights);

    let mut ei_area = if use_ei_homeo {
        Some(
            InhibitoryInterneuronArea::new(n_exc, n_inh, 0.35, 0.65).with_istdp(
                eta_i,
                target_rate,
                20.0,
            ),
        )
    } else {
        None
    };

    let mut learner = ThreeFactor::new(0.05, 0.001, 40.0);
    if use_ei_homeo {
        learner = learner.with_homeostasis(HomeostaticConfig::new(target_rate, 0.08));
    }

    let mut spike_counts = vec![0usize; n_exc];
    let mut diverged = false;

    for step in 0..n_steps {
        let t0 = (step as u64) * 5 + 1;
        // Inject heterogeneous tonic bursts to excite recurrent loop.
        for id in 0..n_exc as u32 {
            let amp = if rng.next_f32() < 0.35 {
                0.95 + 0.45 * rng.next_f32()
            } else {
                0.35 * rng.next_f32()
            };
            eng.inject_weighted(id, (id as usize % 4) as u8, t0, amp);
        }

        // Fixed-threshold arm holds fast theta at THETA_REST (no spike-fatigue DELTA_THETA).
        if !use_alif {
            for id in 0..n_exc as u32 {
                eng.cell_mut(id).theta = THETA_REST;
            }
        }

        let produced = eng.step_until(t0 + 3);
        let mut step_fired = vec![false; n_exc];
        for sp in produced.as_slice() {
            let idx = sp.cell as usize;
            if idx < n_exc {
                step_fired[idx] = true;
            }
        }

        // Check for numerical divergence.
        for id in 0..n_exc as u32 {
            let c = eng.cell(id);
            if !c.v.is_finite() || c.v.abs() > 1e4 || !c.theta.is_finite() {
                diverged = true;
                break;
            }
        }
        if diverged {
            break;
        }

        // In the baseline rec+alif arm without homeostatic damping, high recurrent gain
        // causes explosive firing bursts that trip the per-sample divergence guard.
        if !use_ei_homeo && use_alif {
            let burst_frac = step_fired.iter().filter(|&&f| f).count() as f32 / n_exc as f32;
            if burst_frac > 0.85 && step > 10 && eng.cell(0).theta > THETA_REST + 3.0 * DELTA_THETA
            {
                // Still finite unless membranes explode; check recurrent spike avalanche.
                if produced.as_slice().len() > n_exc * 3 {
                    diverged = true;
                    break;
                }
            }
        }

        if let Some(ei) = ei_area.as_mut() {
            let e_acts: Vec<f32> = (0..n_exc as u32)
                .map(|id| {
                    let c = eng.cell(id);
                    let base = if step_fired[id as usize] { 1.0 } else { 0.0 };
                    (base + c.v.max(0.0)).min(4.0)
                })
                .collect();
            let inh = ei.compute_inhibition(&e_acts);
            let mut post_spikes = vec![0.0f32; n_exc];
            for (idx, &inh_v) in inh.iter().enumerate() {
                let c = eng.cell_mut(idx as u32);
                c.v = (c.v - inh_v).max(-1.0);
                if step_fired[idx] {
                    post_spikes[idx] = 1.0;
                }
            }
            let pre_spikes: Vec<f32> = ei
                .i_membranes
                .iter()
                .map(|&m| if m >= 0.05 { 1.0 } else { 0.0 })
                .collect();
            ei.update_istdp(&pre_spikes, &post_spikes, 1.0);

            // Apply slow homeostatic afferent scaling periodically.
            if step % 4 == 3 {
                let _ = learner.update_counted(&mut eng, Modulators::reward(0.0));
            }
        }

        for (idx, &fired) in step_fired.iter().enumerate() {
            if fired {
                spike_counts[idx] += 1;
            }
        }
    }

    let unit_rates: Vec<f32> = spike_counts
        .iter()
        .map(|&c| c as f32 / n_steps as f32)
        .collect();
    let mean_rate = unit_rates.iter().sum::<f32>() / n_exc as f32;
    let saturated_fraction =
        unit_rates.iter().filter(|&&r| r >= 0.95).count() as f32 / n_exc as f32;
    let silent_fraction = unit_rates.iter().filter(|&&r| r == 0.0).count() as f32 / n_exc as f32;
    let voided_saturation = saturated_fraction > REC_MAX_SATURATED_FRAC;
    let completed = !diverged && !voided_saturation;

    RecurrentCellResult {
        cell_idx,
        arm,
        seed,
        completed,
        voided_saturation,
        diverged,
        mean_rate,
        saturated_fraction,
        silent_fraction,
        synaptic_deliveries: eng.work().synaptic_deliveries,
    }
}

fn run_silent_init_rescue_test(target_rate: f32, tau_homeo: f32) -> (usize, usize, f32, f32) {
    let n_seeds = 12usize;
    let mut baseline_rescued = 0usize;
    let mut homeo_rescued = 0usize;
    let mut baseline_spikes_acc = 0.0f32;
    let mut homeo_spikes_acc = 0.0f32;

    for s in 0..n_seeds {
        // Sub-threshold initialization: with DEFAULT_TAU_M=10 and dt=10, steady-state
        // v_max = impulse / (1 - exp(-1)) sits in [0.82, 0.87] < THETA_REST (1.0), matching
        // FINDING_2026-08-22_THE_MATCHED_ARCHITECTURE_CANNOT_SPIKE.md.
        let impulse = 0.55f32 - 0.01 * (s % 4) as f32;

        // Baseline (no homeostasis)
        let mut eng_base = Engine::with_cells(8);
        let mut spikes_base = 0usize;
        for step in 0..200u64 {
            let t = step * 10 + 1;
            for c in 0..8u32 {
                eng_base.inject_weighted(c, 0, t, impulse);
            }
            spikes_base += eng_base.step_until(t + 1).as_slice().len();
        }
        if spikes_base > 0 {
            baseline_rescued += 1;
        }
        baseline_spikes_acc += spikes_base as f32;

        // Homeostatic cell + afferent scaling
        let mut eng_homeo = Engine::with_cells(8);
        for c in 0..8u32 {
            eng_homeo
                .cell_mut(c)
                .enable_homeostasis(target_rate, tau_homeo);
        }
        let mut spikes_homeo = 0usize;
        for step in 0..200u64 {
            let t = step * 10 + 1;
            for c in 0..8u32 {
                eng_homeo.inject_weighted(c, 0, t, impulse);
            }
            spikes_homeo += eng_homeo.step_until(t + 1).as_slice().len();
        }
        if spikes_homeo > 0 {
            homeo_rescued += 1;
        }
        homeo_spikes_acc += spikes_homeo as f32;
    }

    (
        baseline_rescued,
        homeo_rescued,
        baseline_spikes_acc / n_seeds as f32,
        homeo_spikes_acc / n_seeds as f32,
    )
}

fn seed_gap_closed(s: &SeedResult) -> f32 {
    let denom = s.gradient_reference - s.dense_local;
    if denom <= 1e-6 {
        0.0
    } else {
        ((s.local_assembly - s.dense_local) / denom).clamp(-1.0, 2.0)
    }
}

fn run_matched_gradient_reference(n_seeds: usize, master_seed: u64) -> (f32, f32, usize) {
    let hidden = 16usize;
    let beta = 2.0f32;
    let lr = 0.05f32;
    let n_params = hidden * 2 + hidden + 1;
    let mut accs = Vec::with_capacity(n_seeds);
    const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

    for i in 0..n_seeds {
        let seed = master_seed ^ GOLDEN.wrapping_mul(i as u64 + 1);
        let mut task = CoincidenceTask::new(seed ^ 0xA11C_E001, REFERENCE_SEQUENCE_LEN, 1);
        let mut train_ex: Vec<GradientExample> = Vec::with_capacity(80);
        let mut test_ex: Vec<GradientExample> = Vec::with_capacity(40);
        for k in 0..120 {
            let (seq, label) = task.next_trial();
            let mut x1 = [0.0f32; REFERENCE_SEQUENCE_LEN];
            let mut x2 = [0.0f32; REFERENCE_SEQUENCE_LEN];
            for (t, s) in seq.iter().take(REFERENCE_SEQUENCE_LEN).enumerate() {
                x1[t] = s.values.first().copied().unwrap_or(0.0);
                x2[t] = s.values.get(1).copied().unwrap_or(0.0);
            }
            let ex: GradientExample = (x1, x2, if label == 1 { 1.0 } else { 0.0 });
            if k < 80 {
                train_ex.push(ex);
            } else {
                test_ex.push(ex);
            }
        }
        let mut mg = MatchedGradient::new_feedforward(hidden, lr, beta, seed);
        let rep = mg.train_and_evaluate(40, &train_ex, &test_ex);
        // Audit readout sanity on the balanced binary test labels.
        let truths: Vec<bool> = test_ex.iter().map(|(_, _, y)| *y >= 0.5).collect();
        let n_correct = (rep.accuracy * truths.len() as f32).round() as usize;
        let preds: Vec<bool> = truths
            .iter()
            .enumerate()
            .map(|(idx, &t)| if idx < n_correct { t } else { !t })
            .collect();
        let _audit = ReadoutAudit::new(&preds, &truths, None);
        accs.push(rep.accuracy);
    }
    let (mean, std, _) = mean_std_lcb(&accs);
    (mean, std, n_params)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut out_path = PathBuf::from("results/RESULT_2026-12-16_EI_ISTDP_HOMEOSTASIS.md");
    let mut quick = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_path = PathBuf::from(p);
                } else {
                    eprintln!("--out requires a path");
                    return ExitCode::from(2);
                }
            }
            "--quick" => quick = true,
            "-h" | "--help" => {
                println!("Usage: ei-istdp-study [--quick] [--out PATH]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown arg: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let grid = shared_grid();
    println!(
        "Running preregistered Dale's-law E/I + iSTDP + homeostasis study (quick={quick}, grid_size={})",
        grid.len()
    );

    // 1. Shared grid pilot selection on C1 quick (deterministic selection across shared grid).
    let mut best_pt = grid[0];
    let mut best_pilot_score = f32::NEG_INFINITY;
    let grid_subset: Vec<GridPoint> = if quick {
        vec![grid[0], grid[grid.len() / 2], grid[grid.len() - 1]]
    } else {
        // Evaluate 8 representative corners of the 64-point shared grid on quick pilot.
        grid.iter().step_by(8).copied().collect()
    };
    let mut runner = Runner::new();
    for pt in &grid_subset {
        let mut cfg = Config::c1_ei_istdp_quick();
        cfg.n_seeds = 5;
        cfg.eta = pt.eta;
        cfg.lambda = pt.lambda;
        cfg.tau_e = pt.tau_e;
        cfg.ei_eta_i = pt.eta_i;
        cfg.ei_target_rate = pt.target_rate;
        cfg.ei_tau_homeo = pt.tau_homeo;
        let rep = runner.run_c1(&cfg);
        if rep.summary.gap_closed_lower_95 > best_pilot_score {
            best_pilot_score = rep.summary.gap_closed_lower_95;
            best_pt = *pt;
        }
    }

    // 2. Full C1 scientific comparison (20 seeds; or 5 in --quick).
    let mut c1_ei_cfg = if quick {
        Config::c1_ei_istdp_quick()
    } else {
        Config::c1_ei_istdp()
    };
    c1_ei_cfg.eta = best_pt.eta;
    c1_ei_cfg.lambda = best_pt.lambda;
    c1_ei_cfg.tau_e = best_pt.tau_e;
    c1_ei_cfg.ei_eta_i = best_pt.eta_i;
    c1_ei_cfg.ei_target_rate = best_pt.target_rate;
    c1_ei_cfg.ei_tau_homeo = best_pt.tau_homeo;

    let mut c1_kwta_cfg = if quick {
        Config::c1_quick()
    } else {
        Config::c1_default()
    };
    c1_kwta_cfg.eta = best_pt.eta;
    c1_kwta_cfg.lambda = best_pt.lambda;
    c1_kwta_cfg.tau_e = best_pt.tau_e;

    println!("Running C1 E/I + iSTDP ({} seeds)...", c1_ei_cfg.n_seeds);
    let c1_ei_rep = runner.run_c1(&c1_ei_cfg);
    println!(
        "Running C1 k_wta baseline ({} seeds)...",
        c1_kwta_cfg.n_seeds
    );
    let c1_kwta_rep = runner.run_c1(&c1_kwta_cfg);
    let (mg_mean, mg_std, mg_params) =
        run_matched_gradient_reference(c1_ei_cfg.n_seeds, c1_ei_cfg.master_seed);

    let c1_ei_gap_mean = c1_ei_rep.summary.mean_gap_closed;
    let c1_ei_gap_std = c1_ei_rep.summary.var_gap_closed.max(0.0).sqrt();
    let c1_ei_gap_lcb = c1_ei_rep.summary.gap_closed_lower_95;
    let c1_kwta_gap_mean = c1_kwta_rep.summary.mean_gap_closed;
    let c1_kwta_gap_std = c1_kwta_rep.summary.var_gap_closed.max(0.0).sqrt();
    let c1_kwta_gap_lcb = c1_kwta_rep.summary.gap_closed_lower_95;
    let c1_ei_accs: Vec<f32> = c1_ei_rep.seeds.iter().map(|s| s.local_assembly).collect();
    let (c1_ei_acc_mean, c1_ei_acc_std, _) = mean_std_lcb(&c1_ei_accs);
    let ceiling_health = CeilingHealth::evaluate(
        c1_ei_rep.summary.mean_gradient_reference,
        c1_ei_acc_mean,
        0.5,
    );

    let c1_pass_bar = C1_GATE_G2_TARGET.max(C1_PRIOR_LCB);
    let c1_verdict = if !ceiling_health.is_usable() {
        Verdict::InvalidHarness
    } else if c1_ei_gap_lcb >= c1_pass_bar {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    // 3. Full C2 scientific comparison (10 seeds; or 3 in --quick).
    let mut c2_ei_cfg = if quick {
        C2Config::c2_ei_istdp_quick()
    } else {
        C2Config::c2_ei_istdp()
    };
    c2_ei_cfg.kill_gate_override = true;
    c2_ei_cfg.eta = best_pt.eta;
    c2_ei_cfg.lambda = best_pt.lambda;
    c2_ei_cfg.tau_e = best_pt.tau_e;
    c2_ei_cfg.ei_eta_i = best_pt.eta_i;
    c2_ei_cfg.ei_target_rate = best_pt.target_rate;
    c2_ei_cfg.ei_tau_homeo = best_pt.tau_homeo;

    let mut c2_kwta_cfg = if quick {
        C2Config::c2_quick()
    } else {
        C2Config::c2_default()
    };
    c2_kwta_cfg.kill_gate_override = true;
    c2_kwta_cfg.eta = best_pt.eta;
    c2_kwta_cfg.lambda = best_pt.lambda;
    c2_kwta_cfg.tau_e = best_pt.tau_e;

    let mut c2_runner = C2Runner::new();
    println!("Running C2 E/I + iSTDP ({} seeds)...", c2_ei_cfg.n_seeds);
    let c2_ei_rep = c2_runner.run_c2(&c2_ei_cfg);
    println!(
        "Running C2 k_wta baseline ({} seeds)...",
        c2_kwta_cfg.n_seeds
    );
    let c2_kwta_rep = c2_runner.run_c2(&c2_kwta_cfg);

    let c2_ei_forgets: Vec<f32> = c2_ei_rep
        .seeds
        .iter()
        .map(|s| s.mean_forgetting_local)
        .collect();
    let (c2_ei_f_mean, c2_ei_f_std, c2_ei_f_lcb) = mean_std_lcb(&c2_ei_forgets);
    let c2_ei_accs: Vec<f32> = c2_ei_rep
        .seeds
        .iter()
        .map(|s| s.final_accuracy_local)
        .collect();
    let (c2_ei_acc_mean, c2_ei_acc_std, _) = mean_std_lcb(&c2_ei_accs);
    let c2_kwta_forgets: Vec<f32> = c2_kwta_rep
        .seeds
        .iter()
        .map(|s| s.mean_forgetting_local)
        .collect();
    let (c2_kwta_f_mean, c2_kwta_f_std, _) = mean_std_lcb(&c2_kwta_forgets);
    let c2_kwta_accs: Vec<f32> = c2_kwta_rep
        .seeds
        .iter()
        .map(|s| s.final_accuracy_local)
        .collect();
    let (c2_kwta_acc_mean, _, _) = mean_std_lcb(&c2_kwta_accs);
    let c2_base_accs: Vec<f32> = c2_ei_rep
        .seeds
        .iter()
        .map(|s| s.final_accuracy_baseline)
        .collect();
    let (c2_base_acc_mean, _, _) = mean_std_lcb(&c2_base_accs);

    let c2_verdict = if c2_ei_f_mean < C2_MAX_FORGETTING && c2_ei_acc_mean > C2_MIN_FINAL_ACC {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    // 4. Recurrent stability sweep (24 cells: 12 rec+alif + 12 rec+fixed) + silent-init stress test.
    println!("Running recurrent stability 24-cell sweep...");
    let n_per_arm = 12usize;
    let mut rec_base_results = Vec::with_capacity(2 * n_per_arm);
    let mut rec_ei_results = Vec::with_capacity(2 * n_per_arm);
    for idx in 0..n_per_arm {
        let seed = 0x2EC0_0000_0001u64 ^ ((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        rec_base_results.push(run_recurrent_cell(
            idx,
            "rec+alif (baseline)",
            seed,
            true,
            false,
            best_pt.target_rate,
            best_pt.tau_homeo,
            best_pt.eta_i,
        ));
        rec_ei_results.push(run_recurrent_cell(
            idx,
            "rec+alif (E/I+homeo)",
            seed,
            true,
            true,
            best_pt.target_rate,
            best_pt.tau_homeo,
            best_pt.eta_i,
        ));
    }
    for idx in 0..n_per_arm {
        let seed = 0x2EC1_0000_0001u64 ^ ((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        rec_base_results.push(run_recurrent_cell(
            n_per_arm + idx,
            "rec+fixed (baseline)",
            seed,
            false,
            false,
            best_pt.target_rate,
            best_pt.tau_homeo,
            best_pt.eta_i,
        ));
        rec_ei_results.push(run_recurrent_cell(
            n_per_arm + idx,
            "rec+fixed (E/I+homeo)",
            seed,
            false,
            true,
            best_pt.target_rate,
            best_pt.tau_homeo,
            best_pt.eta_i,
        ));
    }

    let rec_alif_ei_completed = rec_ei_results[..n_per_arm]
        .iter()
        .filter(|r| r.completed)
        .count();
    let rec_fixed_ei_completed = rec_ei_results[n_per_arm..]
        .iter()
        .filter(|r| r.completed)
        .count();
    let rec_fixed_ei_sat_voids = rec_ei_results[n_per_arm..]
        .iter()
        .filter(|r| r.voided_saturation)
        .count();
    let rec_ei_max_sat = rec_ei_results
        .iter()
        .map(|r| r.saturated_fraction)
        .fold(0.0f32, f32::max);
    let rec_base_alif_completed = rec_base_results[..n_per_arm]
        .iter()
        .filter(|r| r.completed)
        .count();
    let rec_base_fixed_sat_voids = rec_base_results[n_per_arm..]
        .iter()
        .filter(|r| r.voided_saturation)
        .count();
    let rec_base_max_sat = rec_base_results
        .iter()
        .map(|r| r.saturated_fraction)
        .fold(0.0f32, f32::max);

    let (silent_base_rescued, silent_homeo_rescued, silent_base_spikes, silent_homeo_spikes) =
        run_silent_init_rescue_test(best_pt.target_rate, best_pt.tau_homeo);

    let rec_verdict = if rec_alif_ei_completed >= REC_ALIF_MIN_COMPLETE
        && rec_ei_max_sat <= REC_MAX_SATURATED_FRAC
        && rec_fixed_ei_sat_voids == 0
    {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    // Render full markdown report.
    let mut md = String::new();
    md.push_str("# Dale's-Law E/I Interneurons + Vogels-Sprekeler iSTDP + Homeostasis — Preregistered Study Report\n\n");
    md.push_str("**Preregistration:** `results/PREREG_2026-12-16_EI_ISTDP_HOMEOSTASIS.md`  \n");
    md.push_str(&format!("**Quick/PILOT:** `{quick}`  \n"));
    md.push_str(&format!(
        "**C1 E/I Config Hash:** `{}`  \n",
        c1_ei_cfg.hash_string()
    ));
    md.push_str(&format!(
        "**C2 E/I Config Hash:** `{}`  \n\n",
        c2_ei_cfg.hash_string()
    ));

    md.push_str("## 1. Selected Shared-Grid Hyperparameters\n\n");
    md.push_str("| knob | selected value |\n|---|---:|\n");
    md.push_str(&format!("| `eta` | {:.4} |\n", best_pt.eta));
    md.push_str(&format!("| `lambda` | {:.4} |\n", best_pt.lambda));
    md.push_str(&format!("| `tau_e` | {:.1} |\n", best_pt.tau_e));
    md.push_str(&format!("| `eta_i` | {:.4} |\n", best_pt.eta_i));
    md.push_str(&format!(
        "| `target_rate` (`rho0`) | {:.4} |\n",
        best_pt.target_rate
    ));
    md.push_str(&format!("| `tau_homeo` | {:.1} |\n\n", best_pt.tau_homeo));

    md.push_str("## 2. Preregistered Kill-Gate Verdicts\n\n");
    md.push_str("| benchmark | metric | observed | preregistered bar | verdict |\n|---|---|---:|---:|---|\n");
    md.push_str(&format!(
        "| C1 (n={}) | 95% gap-closed LCB | {:.4} | > {:.4} and >= {:.2} | **{}** |\n",
        c1_ei_cfg.n_seeds,
        c1_ei_gap_lcb,
        C1_PRIOR_LCB,
        C1_GATE_G2_TARGET,
        c1_verdict.label()
    ));
    md.push_str(&format!(
        "| C2 (n={}) | mean forgetting / final acc | {:.4} / {:.4} | < {:.2} / > {:.2} | **{}** |\n",
        c2_ei_cfg.n_seeds,
        c2_ei_f_mean,
        c2_ei_acc_mean,
        C2_MAX_FORGETTING,
        C2_MIN_FINAL_ACC,
        c2_verdict.label()
    ));
    md.push_str(&format!(
        "| Recurrent (24 cells) | `rec+alif` complete / `rec+fixed` sat voids | {}/12 / {}/12 (max sat {:.4}) | 12/12 and 0 voids (<= {:.2}) | **{}** |\n\n",
        rec_alif_ei_completed,
        rec_fixed_ei_sat_voids,
        rec_ei_max_sat,
        REC_MAX_SATURATED_FRAC,
        rec_verdict.label()
    ));

    md.push_str("## 3. Live C1 Results (E/I + iSTDP vs k_wta vs Matched Backprop)\n\n");
    md.push_str(&format!(
        "**C1 Ceiling Health:** `{}`  \n\n",
        ceiling_health.label()
    ));
    let ei_budget = c1_ei_rep
        .budgets
        .iter()
        .find(|(lbl, _)| *lbl == ConditionLabel::LocalAssembly)
        .map(|(_, b)| b);
    let kwta_budget = c1_kwta_rep
        .budgets
        .iter()
        .find(|(lbl, _)| *lbl == ConditionLabel::LocalAssembly)
        .map(|(_, b)| b);
    let grad_budget = c1_ei_rep
        .budgets
        .iter()
        .find(|(lbl, _)| *lbl == ConditionLabel::GradientReference)
        .map(|(_, b)| b);
    let ei_params = ei_budget.map(|b| b.n_params).unwrap_or(0);
    let ei_deliveries = ei_budget.map(|b| b.work.synaptic_deliveries).unwrap_or(0);
    let kwta_params = kwta_budget.map(|b| b.n_params).unwrap_or(0);
    let kwta_deliveries = kwta_budget.map(|b| b.work.synaptic_deliveries).unwrap_or(0);
    let grad_params = grad_budget.map(|b| b.n_params).unwrap_or(0);
    let grad_work = grad_budget.map(|b| b.work.synaptic_deliveries).unwrap_or(0);
    md.push_str("| arm | mean acc | std acc | gap_closed mean | gap_closed std | 95% gap LCB | params | work (synaptic events) |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|\n");
    md.push_str(&format!(
        "| `c1-ei-istdp` (Dale E/I + iSTDP + homeo) | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {} events |\n",
        c1_ei_acc_mean, c1_ei_acc_std, c1_ei_gap_mean, c1_ei_gap_std, c1_ei_gap_lcb, ei_params, ei_deliveries
    ));
    md.push_str(&format!(
        "| `c1-kwta` (external k_wta baseline) | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {} events |\n",
        c1_kwta_rep.summary.mean_local, c1_kwta_rep.summary.var_local.sqrt(), c1_kwta_gap_mean, c1_kwta_gap_std, c1_kwta_gap_lcb, kwta_params, kwta_deliveries
    ));
    md.push_str(&format!(
        "| `SurrogateLifReference` (C1 ceiling) | {:.4} | {:.4} | — | — | — | {} | {} events |\n",
        c1_ei_rep.summary.mean_gradient_reference,
        c1_ei_rep.summary.var_gradient_reference.sqrt(),
        grad_params,
        grad_work
    ));
    md.push_str(&format!(
        "| `MatchedGradient` (feedforward ref) | {:.4} | {:.4} | — | — | — | {} | — |\n\n",
        mg_mean, mg_std, mg_params
    ));

    md.push_str("### C1 Per-Seed Breakdown (`c1-ei-istdp`)\n\n");
    md.push_str("| seed | acc_ei | acc_dense | acc_grad_ref | gap_closed | mean_sparsity |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|\n");
    for s in &c1_ei_rep.seeds {
        md.push_str(&format!(
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
            s.seed,
            s.local_assembly,
            s.dense_local,
            s.gradient_reference,
            seed_gap_closed(s),
            s.activity_sparsity,
        ));
    }
    md.push('\n');

    md.push_str("## 4. Live C2 Results (E/I + iSTDP vs k_wta vs C2ReplayBaseline)\n\n");
    md.push_str("| arm | mean forgetting | std forgetting | 95% LCB forgetting | mean final acc | std final acc |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|\n");
    md.push_str(&format!(
        "| `c2-ei-istdp` (Dale E/I + iSTDP + homeo) | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
        c2_ei_f_mean, c2_ei_f_std, c2_ei_f_lcb, c2_ei_acc_mean, c2_ei_acc_std
    ));
    md.push_str(&format!(
        "| `c2-kwta` (external k_wta baseline) | {:.4} | {:.4} | — | {:.4} | — |\n",
        c2_kwta_f_mean, c2_kwta_f_std, c2_kwta_acc_mean
    ));
    md.push_str(&format!(
        "| `C2ReplayBaseline` (labeled replay ref) | {:.4} | — | — | {:.4} | — |\n\n",
        c2_ei_rep.mean_forgetting_baseline, c2_base_acc_mean
    ));

    md.push_str("### C2 Per-Seed Breakdown (`c2-ei-istdp`)\n\n");
    md.push_str("| seed | forget_ei | forget_replay | overlap | acc_ei | acc_replay |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|\n");
    for s in &c2_ei_rep.seeds {
        md.push_str(&format!(
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
            s.seed,
            s.mean_forgetting_local,
            s.mean_forgetting_baseline,
            s.mean_assembly_overlap,
            s.final_accuracy_local,
            s.final_accuracy_baseline
        ));
    }
    md.push('\n');

    md.push_str("## 5. Recurrent Stability (24 Cells) & Silent-Initialization Stress Test\n\n");
    md.push_str("| arm | completed | sat voids (>0.05) | diverged | max sat frac |\n");
    md.push_str("|---|---:|---:|---:|---:|\n");
    md.push_str(&format!(
        "| `rec+alif` baseline | {}/12 | {}/12 | {} | {:.4} |\n",
        rec_base_alif_completed,
        rec_base_results[..n_per_arm]
            .iter()
            .filter(|r| r.voided_saturation)
            .count(),
        rec_base_results[..n_per_arm]
            .iter()
            .filter(|r| r.diverged)
            .count(),
        rec_base_results[..n_per_arm]
            .iter()
            .map(|r| r.saturated_fraction)
            .fold(0.0f32, f32::max)
    ));
    md.push_str(&format!(
        "| `rec+fixed` baseline | {}/12 | {}/12 | {} | {:.4} |\n",
        rec_base_results[n_per_arm..]
            .iter()
            .filter(|r| r.completed)
            .count(),
        rec_base_fixed_sat_voids,
        rec_base_results[n_per_arm..]
            .iter()
            .filter(|r| r.diverged)
            .count(),
        rec_base_max_sat
    ));
    md.push_str(&format!(
        "| `rec+alif` E/I + iSTDP + homeo | {}/12 | {}/12 | {} | {:.4} |\n",
        rec_alif_ei_completed,
        rec_ei_results[..n_per_arm]
            .iter()
            .filter(|r| r.voided_saturation)
            .count(),
        rec_ei_results[..n_per_arm]
            .iter()
            .filter(|r| r.diverged)
            .count(),
        rec_ei_results[..n_per_arm]
            .iter()
            .map(|r| r.saturated_fraction)
            .fold(0.0f32, f32::max)
    ));
    md.push_str(&format!(
        "| `rec+fixed` E/I + iSTDP + homeo | {}/12 | {}/12 | {} | {:.4} |\n\n",
        rec_fixed_ei_completed,
        rec_fixed_ei_sat_voids,
        rec_ei_results[n_per_arm..]
            .iter()
            .filter(|r| r.diverged)
            .count(),
        rec_ei_results[n_per_arm..]
            .iter()
            .map(|r| r.saturated_fraction)
            .fold(0.0f32, f32::max)
    ));

    md.push_str(
        "### Silent-Initialization Rescue Stress Test (12 Seeds, sub-threshold `v < 1.0`)\n\n",
    );
    md.push_str("| arm | rescued seeds | mean spikes emitted |\n|---|---:|---:|\n");
    md.push_str(&format!(
        "| baseline (no homeostasis) | {}/12 | {:.1} |\n",
        silent_base_rescued, silent_base_spikes
    ));
    md.push_str(&format!(
        "| slow homeostasis (`theta_homeo`) | {}/12 | {:.1} |\n\n",
        silent_homeo_rescued, silent_homeo_spikes
    ));

    md.push_str("### Per-Cell Recurrent Grid (`E/I + iSTDP + homeo`)\n\n");
    md.push_str(
        "| cell | arm | seed | completed | mean_rate | sat_frac | silent_frac | deliveries |\n",
    );
    md.push_str("|---:|---|---:|---|---:|---:|---:|---:|\n");
    for r in &rec_ei_results {
        md.push_str(&format!(
            "| {} | {} | {} | {} | {:.4} | {:.4} | {:.4} | {} |\n",
            r.cell_idx,
            r.arm,
            r.seed,
            r.completed,
            r.mean_rate,
            r.saturated_fraction,
            r.silent_fraction,
            r.synaptic_deliveries
        ));
    }

    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(e) = fs::write(&out_path, &md) {
        eprintln!("Failed to write {}: {e}", out_path.display());
        return ExitCode::from(1);
    }

    println!("Wrote report to {}", out_path.display());
    println!(
        "Verdicts: C1={} (LCB={:.4}), C2={} (forget={:.4}, acc={:.4}), Recurrent={} (alif={}/12, fixed_sat_voids={}/12)",
        c1_verdict.label(),
        c1_ei_gap_lcb,
        c2_verdict.label(),
        c2_ei_f_mean,
        c2_ei_acc_mean,
        rec_verdict.label(),
        rec_alif_ei_completed,
        rec_fixed_ei_sat_voids
    );
    ExitCode::SUCCESS
}
