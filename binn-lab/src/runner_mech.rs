//! Mechanism diagnostic runner (`c1-mech-*`).
//!
//! Aggregates one-step loss-drop / eligibility-energy across seeds on the
//! matched feed-forward dense-LIF coincidence forward.

use binn_learn::{run_mech_diagnostic, MechArmMetrics, REFERENCE_SEQUENCE_LEN};

use crate::mech_config::MechConfig;
use crate::runner::{freeze_trials, samples_to_gradient_examples};

/// Per-seed arm metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct MechSeedResult {
    pub seed: u64,
    pub arms: Vec<MechArmMetrics>,
}

/// Aggregated mechanism report.
#[derive(Clone, Debug, PartialEq)]
pub struct MechReport {
    pub config_hash: String,
    pub protocol_version: u64,
    pub seeds: Vec<MechSeedResult>,
    pub mean_arms: Vec<MechArmMetrics>,
    pub pilot: bool,
}

#[derive(Default)]
pub struct MechRunner;

impl MechRunner {
    pub fn new() -> Self {
        Self
    }

    pub fn run(&mut self, config: &MechConfig) -> MechReport {
        assert!(config.base.n_seeds >= 1);
        assert_eq!(
            config.base.sequence_len, REFERENCE_SEQUENCE_LEN,
            "mech diagnostic requires sequence_len={REFERENCE_SEQUENCE_LEN}"
        );

        let mut seeds = Vec::with_capacity(config.base.n_seeds);
        for seed in config.seeds() {
            seeds.push(run_seed(config, seed));
        }
        let mean_arms = mean_over_seeds(&seeds);
        let pilot = config.quick || config.base.n_seeds < config.scientific_n_seeds;
        MechReport {
            config_hash: config.hash_string(),
            protocol_version: config.protocol_version,
            seeds,
            mean_arms,
            pilot,
        }
    }

    pub fn render_markdown(report: &MechReport, config: &MechConfig) -> String {
        use crate::logging::{Alignment, ReportBuilder};
        let mut rb = ReportBuilder::new();
        rb.title("BINN credit mechanism diagnostic (C1-MECH)")
            .paragraph(
                "**claim_axis:** Mechanism measurement (recording)\n\
                 **object_under_test:** One-step update usefulness on frozen matched dense-LIF\n\
                 **may_claim:** Relative loss-drop / eligibility-energy across credit rules\n\
                 **must_not_claim:** Gate G2 reopen; neuromorphic SOTA; “local learning impossible”",
            )
            .paragraph(
                "Does **not** mutate frozen hashes `c1-118207fbc3eaba53`, \
                 `c1-match-5dc6822e71229e9e`, `c1-dfa-*`, or `c1-rl-*`.",
            )
            .bullet(format!(
                "schedule: **{}**",
                if report.pilot {
                    "PILOT (development only — not a scientific verdict)"
                } else {
                    "SCIENTIFIC"
                }
            ))
            .bullet(format!("config hash: `{}`", report.config_hash))
            .bullet(format!("protocol version: {}", report.protocol_version))
            .bullet(format!("seeds: {}", config.base.n_seeds))
            .bullet(format!("probes/seed: {}", config.n_probe))
            .bullet(format!(
                "hidden / β: {} / {:.1}",
                config.base.n_hidden, config.base.surrogate_beta
            ))
            .bullet("forward: feed-forward matched dense-LIF (wrec=0)")
            .bullet("warm-start: 30 SuperSpike epochs on probe set, then freeze")
            .blank_line()
            .h2("Primary metrics (means)")
            .table(
                &[
                    ("arm", Alignment::Left),
                    ("loss_drop", Alignment::Right),
                    ("loss_drop_rotate", Alignment::Right),
                    ("elig_energy_capture", Alignment::Right),
                ],
                |t| {
                    for a in &report.mean_arms {
                        t.row([
                            format!("`{}`", a.arm),
                            format!("{:.6}", a.loss_drop),
                            format!("{:.6}", a.loss_drop_rotate),
                            format!("{:.4}", a.elig_energy_capture),
                        ]);
                    }
                },
            )
            .paragraph(
                "`loss_drop` = BCE decrease after a **unit-norm** one-step `win` update. \
                 `loss_drop_rotate` shuffles the same-norm vector (direction control). \
                 `elig_energy_capture` = fraction of SuperSpike ‖∇L‖² on synapses with |E|>ε \
                 (shared E; identical across arms).",
            )
            .h2("Secondary (not headline)")
            .table(
                &[
                    ("arm", Alignment::Left),
                    ("cosine(Δw, −∇L_SS)", Alignment::Right),
                    ("sign_agree", Alignment::Right),
                ],
                |t| {
                    for a in &report.mean_arms {
                        t.row([
                            format!("`{}`", a.arm),
                            format!("{:.4}", a.cosine_vs_ss),
                            format!("{:.4}", a.sign_agree_vs_ss),
                        ]);
                    }
                },
            )
            .h2("Per-seed loss_drop");
        let mut cols: Vec<(&str, Alignment)> = vec![("seed", Alignment::Right)];
        for a in &report.mean_arms {
            cols.push((a.arm, Alignment::Right));
        }
        rb.table(&cols, |t| {
            for s in &report.seeds {
                let mut cells = Vec::with_capacity(s.arms.len() + 1);
                cells.push(s.seed.to_string());
                for a in &s.arms {
                    cells.push(format!("{:.6}", a.loss_drop));
                }
                t.row(cells);
            }
        })
        .h2("Reproduce")
        .raw(
            "```bash\n\
             cargo run --locked --release -p binn-lab --bin c1 -- --matched-mech --quick \\\n\
               --out results/c1_credit_mech.md\n\
             cargo run --locked --release -p binn-lab --bin c1 -- --matched-mech \\\n\
               --out results/c1_credit_mech.md\n\
             ```\n",
        );
        rb.finish()
    }
}

fn run_seed(config: &MechConfig, seed: u64) -> MechSeedResult {
    let split = freeze_trials(&config.base, seed);
    let mut train = samples_to_gradient_examples(&split.train);
    if train.len() > config.n_probe {
        train.truncate(config.n_probe);
    }
    let report = run_mech_diagnostic(
        config.base.n_hidden,
        config.base.surrogate_beta,
        seed,
        &train,
    );
    MechSeedResult {
        seed,
        arms: report.arms,
    }
}

fn mean_over_seeds(seeds: &[MechSeedResult]) -> Vec<MechArmMetrics> {
    if seeds.is_empty() {
        return Vec::new();
    }
    let n_arms = seeds[0].arms.len();
    let inv = 1.0 / seeds.len() as f32;
    let mut out = Vec::with_capacity(n_arms);
    for i in 0..n_arms {
        let arm = seeds[0].arms[i].arm;
        let mut m = MechArmMetrics {
            arm,
            loss_drop: 0.0,
            loss_drop_rotate: 0.0,
            elig_energy_capture: 0.0,
            cosine_vs_ss: 0.0,
            sign_agree_vs_ss: 0.0,
        };
        for s in seeds {
            let a = &s.arms[i];
            assert_eq!(a.arm, arm);
            m.loss_drop += a.loss_drop;
            m.loss_drop_rotate += a.loss_drop_rotate;
            m.elig_energy_capture += a.elig_energy_capture;
            m.cosine_vs_ss += a.cosine_vs_ss;
            m.sign_agree_vs_ss += a.sign_agree_vs_ss;
        }
        m.loss_drop *= inv;
        m.loss_drop_rotate *= inv;
        m.elig_energy_capture *= inv;
        m.cosine_vs_ss *= inv;
        m.sign_agree_vs_ss *= inv;
        out.push(m);
    }
    out
}
