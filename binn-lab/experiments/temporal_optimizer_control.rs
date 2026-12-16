//! v147 — can the local arm learn *at all*, and is the v144 gap the optimiser?
//!
//! # What v144 actually compared
//!
//! ```text
//! ceiling:   train_bptt(..)      -> Adam::new(model)          // adaptive, momentum
//! treatment: train_feedback(..)  -> apply_sgd_step(.., 0.005) // plain SGD, one fixed lr
//! ```
//!
//! "BPTT 1.0000 vs matched RFB 0.2533" therefore varies **two** things at once:
//! the credit pathway *and* the optimiser. Adam is far more forgiving on
//! badly-scaled problems, and this codebase has produced three scale artifacts
//! in a week. On top of that, v144 trained on 200 examples × 20 epochs = 4 000
//! updates, with `lr` never swept — a REINFORCE-family local rule typically
//! needs an order of magnitude more.
//!
//! Before "local rules fail on shortcut-resistant tasks" can be claimed, those
//! confounds have to be removed.
//!
//! # Design
//!
//! Difficulty is fixed at the **easiest** setting, where v144 measured BPTT at
//! 1.0000. If the local arm cannot learn there, no harder setting matters.
//!
//! | Axis | Levels |
//! |---|---|
//! | Accessibility | `Accessible` (rate shortcut exists), `Immune` (v144 construction) |
//! | Arm | `feedback-sgd`, `bptt-sgd` (**optimiser-matched ceiling**), `bptt-adam` (best-achievable) |
//! | Budget | (200, 20), (1000, 20), (1000, 100) as (n_train, epochs) |
//! | Learning rate | 0.001 / 0.005 / 0.02 / 0.08 for both SGD arms |
//!
//! `bptt-sgd` is the honest one-variable contrast: same update rule, same step
//! size, only the gradients differ. `bptt-adam` is kept as a separate reference
//! and is **not** the comparison of record.
//!
//! # Questions, in dependency order
//!
//! - **Q1 (capability).** Does `feedback-sgd` ever clear chance on *Accessible*?
//!   If not, the multiclass local path is broken and nothing downstream stands.
//! - **Q2 (optimiser).** How much of the v144 gap is `bptt-adam` − `bptt-sgd`?
//!   That component is optimiser, not credit assignment.
//! - **Q3 (shortcut).** At matched optimiser and best budget/lr, how much does
//!   `feedback-sgd` lose going Accessible → Immune? *That* is the shortcut effect.
//!
//! Learning curves are recorded, not just final accuracy, so "never learned" is
//! distinguishable from "learned then collapsed". Realised step RMS and hidden
//! modulator RMS are reported per cell — the instrumentation `train_*` already
//! returns and v144 discarded.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use binn_data::{RateAccessibility, TemporalDifficulty, TEMPORAL_ORDER_CHANCE};
use binn_lab::{
    run_temporal_sweep_cell, select_best_by_validation, SelectedTemporalCell, TemporalBudget,
    TemporalSweepArm, TemporalSweepCell, TemporalSweepCellConfig,
};
use binn_learn::ADAM_LR;

const PROTOCOL_VERSION: u64 = 147;
const MASTER_SEED: u64 = 0x7E4A_5147_0000_0001;

/// Easiest v144 setting: BPTT measured 1.0000 there.
const DIFFICULTY: TemporalDifficulty = TemporalDifficulty::new(0, 4);
/// Margin above chance required to call an arm "learning".
const LEARNS_MARGIN: f32 = 0.10;
/// Checkpoints per run, for the validation learning curve.
const CHECKPOINTS: usize = 5;

fn accessibility_label(a: RateAccessibility) -> &'static str {
    match a {
        RateAccessibility::Accessible => "accessible",
        RateAccessibility::Immune => "immune",
    }
}

fn learns(selected: &SelectedTemporalCell<'_>) -> bool {
    selected.mean_test_acc() >= TEMPORAL_ORDER_CHANCE + LEARNS_MARGIN
}

fn main() -> ExitCode {
    if let Err(error) = binn_lab::authorize_campaign(binn_lab::CampaignKind::Optimizer) {
        eprintln!("temporal-optimizer-control: {error}");
        return ExitCode::from(3);
    }
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut wide = false;
    let mut out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--wide" => wide = true,
            "--out" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("--out requires a path");
                    return ExitCode::from(2);
                };
                out = Some(PathBuf::from(v));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: cargo run --release -p binn-lab --bin temporal-optimizer-control -- \\\n\
                     \x20 [--quick] [--wide] [--out PATH]\n\n\
                     v147: separates the credit pathway from the optimiser and the training\n\
                     budget, on the easiest v144 difficulty.\n\n\
                     --quick  smoke, non-citable (~1 min)\n\
                     (default) 3 seeds, 4 lrs, budgets to 100k updates (~15 min)\n\
                     --wide    10 seeds, 6 lrs, budgets to 1M updates (~6-12 h).\n\
                     \x20         Use when a negative Q1 must not be dismissible as\n\
                     \x20         under-powered."
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let n_seeds = if quick {
        1
    } else if wide {
        10
    } else {
        3
    };
    let n_val = if quick { 40 } else { 200 };
    let n_test = if quick { 40 } else { 200 };
    let hidden = if quick { 16 } else { 64 };
    let budgets: Vec<TemporalBudget> = if quick {
        vec![TemporalBudget {
            n_train: 100,
            epochs: 5,
        }]
    } else if wide {
        vec![
            TemporalBudget {
                n_train: 200,
                epochs: 20,
            },
            TemporalBudget {
                n_train: 1000,
                epochs: 100,
            },
            TemporalBudget {
                n_train: 5000,
                epochs: 200,
            },
        ]
    } else {
        vec![
            TemporalBudget {
                n_train: 200,
                epochs: 20,
            },
            TemporalBudget {
                n_train: 1000,
                epochs: 20,
            },
            TemporalBudget {
                n_train: 1000,
                epochs: 100,
            },
        ]
    };
    let lrs: Vec<f32> = if quick {
        vec![0.005, 0.02]
    } else if wide {
        vec![0.0005, 0.001, 0.005, 0.02, 0.08, 0.2]
    } else {
        vec![0.001, 0.005, 0.02, 0.08]
    };

    println!("========================================================================");
    println!("v{PROTOCOL_VERSION} temporal optimiser / budget control");
    println!(
        "difficulty=({}, {}) seeds={n_seeds} hidden={hidden} n_val={n_val} n_test={n_test}",
        DIFFICULTY.jitter_radius, DIFFICULTY.distractor_events
    );
    println!("========================================================================\n");

    let mut cells: Vec<TemporalSweepCell> = Vec::new();

    for accessibility in [RateAccessibility::Accessible, RateAccessibility::Immune] {
        for arm in [
            TemporalSweepArm::FeedbackSgd,
            TemporalSweepArm::BpttSgd,
            TemporalSweepArm::BpttAdam,
        ] {
            for budget in &budgets {
                #[allow(clippy::useless_vec)]
                let arm_lrs: Vec<f32> = if arm.uses_lr() {
                    lrs.clone()
                } else {
                    vec![ADAM_LR]
                };
                for &lr in &arm_lrs {
                    let cfg = TemporalSweepCellConfig {
                        accessibility,
                        arm,
                        budget: *budget,
                        lr,
                        n_seeds,
                        n_val,
                        n_test,
                        hidden,
                        checkpoints: CHECKPOINTS,
                        difficulty: DIFFICULTY,
                        master_seed: MASTER_SEED,
                    };
                    let cell = match run_temporal_sweep_cell(&cfg) {
                        Ok(c) => c,
                        Err(e) => {
                            eprintln!("sweep cell failed: {e}");
                            return ExitCode::from(1);
                        }
                    };
                    println!(
                        "  {:<11} {:<22} n={:<5} ep={:<4} lr={:<7.4} val_acc={:.4} step_rms={:.3e} ({:.1}s)",
                        accessibility_label(accessibility),
                        arm.label(),
                        budget.n_train,
                        budget.epochs,
                        lr,
                        cell.mean_val_acc(),
                        cell.step_rms,
                        cell.wall_secs
                    );
                    cells.push(cell);
                }
            }
        }
    }

    let report = render(&cells, n_seeds, n_val, n_test, hidden, quick);
    println!("\n{report}");
    if let Some(path) = &out {
        if let Err(e) = fs::write(path, &report) {
            eprintln!("failed to write {}: {e}", path.display());
            return ExitCode::from(1);
        }
        println!("Report saved to: {}", path.display());
    }
    ExitCode::SUCCESS
}

fn best(
    cells: &[TemporalSweepCell],
    accessibility: RateAccessibility,
    arm: TemporalSweepArm,
) -> Option<SelectedTemporalCell<'_>> {
    select_best_by_validation(cells, |c| c.accessibility == accessibility && c.arm == arm)
}

fn render(
    cells: &[TemporalSweepCell],
    n_seeds: usize,
    n_val: usize,
    n_test: usize,
    hidden: usize,
    quick: bool,
) -> String {
    let mut rows = String::new();
    for c in cells {
        let curve = c
            .val_curve
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join(" → ");
        let _ = writeln!(
            rows,
            "| {} | {} | {} | {} | {:.4} | {:.4} | {:.4} | {curve} | {:.3e} | {:.3e} |",
            accessibility_label(c.accessibility),
            c.arm.label(),
            c.budget.n_train,
            c.budget.epochs,
            c.lr,
            c.mean_val_acc(),
            c.val_se(),
            c.step_rms,
            c.modulator_rms,
        );
    }

    let fb_acc = best(
        cells,
        RateAccessibility::Accessible,
        TemporalSweepArm::FeedbackSgd,
    );
    let fb_imm = best(
        cells,
        RateAccessibility::Immune,
        TemporalSweepArm::FeedbackSgd,
    );
    let sgd_acc = best(
        cells,
        RateAccessibility::Accessible,
        TemporalSweepArm::BpttSgd,
    );
    let adam_acc = best(
        cells,
        RateAccessibility::Accessible,
        TemporalSweepArm::BpttAdam,
    );

    let q1 = fb_acc.map(|c| learns(&c)).unwrap_or(false);
    let optimiser_gap = match (adam_acc, sgd_acc) {
        (Some(a), Some(s)) => a.mean_test_acc() - s.mean_test_acc(),
        _ => f32::NAN,
    };
    let shortcut_gap = match (fb_acc, fb_imm) {
        (Some(a), Some(i)) => a.mean_test_acc() - i.mean_test_acc(),
        _ => f32::NAN,
    };

    let (lo, hi) = fb_acc
        .map(|c| c.test_ci_95())
        .unwrap_or((f32::NAN, f32::NAN));

    let interpretation = if !q1 {
        "**Q1 FAILS — the local arm does not learn even where a rate shortcut exists.** \
         The multiclass feedback path is broken or mis-scaled; the v144 chance result says \
         nothing about shortcut resistance. Debug `feedback_gradients` before any claim. \
         Compare `step_rms` between `feedback-sgd` and `bptt-sgd` at the same lr: if they \
         differ by an order of magnitude, the feedback projection is rescaling the update \
         and the learning rates are not comparable."
            .to_string()
    } else if shortcut_gap.is_finite() && shortcut_gap >= LEARNS_MARGIN {
        format!(
            "**Q1 passes, Q3 supported.** The local arm learns the rate-accessible task \
             (held-out test {:.4}, seed-level 95% CI [{lo:.4}, {hi:.4}]) and loses {shortcut_gap:+.4} going to the \
             rate-immune construction. That is the shortcut effect, measured at matched \
             optimiser. Of the original v144 gap, {optimiser_gap:+.4} is attributable to \
             Adam-vs-SGD alone and must be subtracted before any credit-assignment claim.",
            fb_acc.map(|c| c.mean_test_acc()).unwrap_or(f32::NAN)
        )
    } else {
        format!(
            "**Q1 passes, Q3 not supported.** The local arm learns the accessible task but \
             loses only {shortcut_gap:+.4} on the immune one — so shortcut-resistance is not \
             what breaks it. Optimiser contribution to the v144 gap: {optimiser_gap:+.4}. \
             Re-examine whether v144's chance result came from budget or learning rate rather \
             than task structure."
        )
    };

    format!(
        "# v{PROTOCOL_VERSION} — temporal optimiser / budget control\n\n\
        **Schedule:** {} · difficulty ({}, {}) · seeds {n_seeds} · hidden {hidden} · n_val {n_val} · n_test {n_test}  \n\
        **Chance:** {TEMPORAL_ORDER_CHANCE:.4} · **learns threshold:** chance + {LEARNS_MARGIN:.2}\n\n\
        ## Why this run exists\n\n\
        v144 compared `train_bptt` (**Adam**) against `train_feedback` (**plain SGD, lr fixed \
        at 0.005**) on 200 examples × 20 epochs, with no learning-rate sweep. That varies the \
        credit pathway, the optimiser and the budget simultaneously. `bptt-sgd` below is the \
        optimiser-matched ceiling — same update rule, same step size, only the gradients \
        differ. It, not `bptt-adam`, is the comparison of record.\n\n\
        ## Grid (validation selection only)\n\n\
        | Accessibility | Arm | n_train | epochs | lr | Val acc | Val SE | Val learning curve | Step RMS | Modulator RMS |\n\
        |---|---|---:|---:|---:|---:|---:|---|---:|---:|\n\
        {rows}\n\
        ## Questions (held-out test on validation-selected cells)\n\n\
        | ID | Question | Measured | Verdict |\n\
        |---|---|---|---|\n\
        | Q1 | Does `feedback-sgd` learn the **rate-accessible** task at all? | test {:.4} (95% CI [{lo:.4}, {hi:.4}]) | {} |\n\
        | Q2 | How much of the v144 gap is optimiser? (`bptt-adam` − `bptt-sgd`) | {optimiser_gap:+.4} | descriptive |\n\
        | Q3 | Shortcut effect at matched optimiser (accessible − immune, feedback arm) | {shortcut_gap:+.4} | descriptive |\n\n\
        ## Interpretation\n\n\
        {interpretation}\n\n\
        ## Non-claims\n\n\
        - Q2 and Q3 are **descriptive**; neither is a preregistered hypothesis test.\n\
        - A `--quick` run is non-citable.\n\
        - This run fixes difficulty at the easiest setting. It says nothing about harder ones.\n\
        - `bptt-adam` is a best-achievable reference, **not** a matched ceiling. Do not quote \
        a gap against it as a credit-assignment result.\n",
        if quick { "QUICK / non-citable" } else { "scientific" },
        DIFFICULTY.jitter_radius,
        DIFFICULTY.distractor_events,
        fb_acc.map(|c| c.mean_test_acc()).unwrap_or(f32::NAN),
        if q1 { "learns" } else { "does not learn" },
    )
}
