//! Matched-architecture EventProp H2H runner (protocol v28).
//!
//! Paired arms share one recurrent dense-LIF forward ([`MatchedArch`]); learning
//! rule is the only variable. Primary arm: [`MatchedEventProp`] (discrete
//! spike-triggered adjoint). Ceiling: [`MatchedGradient`] (SuperSpike BPTT).
//!
//! Does not reopen protocol-v2 or mutate `c1-match-*` / `c1-dfa-*` / `c1-rl-*`.

use std::time::Instant;

use binn_data::WorkCounters;
use binn_learn::{
    GradientExample, MatchedEventProp, MatchedGradient, ParameterCount, DEFAULT_MATCHED_BETA,
    MATCHED_EVENTPROP_LABEL, MATCHED_GRADIENT_LABEL, REFERENCE_SEQUENCE_LEN,
};

use crate::benchmark_harness::{
    safe_work_per_accuracy, ArmRole, BenchmarkArm, BenchmarkHarness, BudgetTarget, MeasuredArm,
    MeasuredArmSummary, ParityReport,
};
use crate::eventprop_match_config::{EventPropMatchConfig, C1_EVENTPROP_CHANCE_BASELINE};
use crate::runner::{freeze_trials, mean_var, samples_to_gradient_examples, GateG2Verdict};
use crate::runner_match::gap_closed_matched;

/// Per-seed accuracies and gap_closed_eventprop.
#[derive(Clone, Debug, PartialEq)]
pub struct EventPropMatchSeedResult {
    pub seed: u64,
    pub matched_eventprop: f32,
    pub matched_gradient: f32,
    pub gap_closed_eventprop: f32,
}

/// Aggregated matched-EventProp report.
#[derive(Clone, Debug, PartialEq)]
pub struct EventPropMatchReport {
    pub config_hash: String,
    pub protocol_version: u64,
    pub seeds: Vec<EventPropMatchSeedResult>,
    pub mean_matched_eventprop: f32,
    pub variance_matched_eventprop: f32,
    pub mean_matched_gradient: f32,
    pub variance_matched_gradient: f32,
    pub mean_gap_closed_eventprop: f32,
    pub variance_gap_closed_eventprop: f32,
    pub gap_closed_eventprop_lower_95: f32,
    pub verdict: GateG2Verdict,
    pub pilot: bool,
    pub measured_arms: Vec<MeasuredArmSummary>,
    pub parity: ParityReport,
}

#[derive(Default)]
pub struct EventPropMatchRunner;

impl EventPropMatchRunner {
    pub fn new() -> Self {
        Self
    }

    /// Run EventProp + SuperSpike on identical frozen splits.
    pub fn run(&mut self, config: &EventPropMatchConfig) -> EventPropMatchReport {
        assert!(config.base.n_seeds >= 1);
        assert!(config.base.bptt_epochs >= 1);
        assert_eq!(
            config.base.sequence_len, REFERENCE_SEQUENCE_LEN,
            "matched-eventprop requires sequence_len={REFERENCE_SEQUENCE_LEN}"
        );
        assert!(
            (config.chance_baseline - C1_EVENTPROP_CHANCE_BASELINE).abs() < 1e-6,
            "chance baseline is locked at {C1_EVENTPROP_CHANCE_BASELINE}"
        );

        let harness = BenchmarkHarness::strict();
        let mut seeds = Vec::with_capacity(config.base.n_seeds);
        let mut measured_arms = Vec::new();
        let mut parity_report: Option<ParityReport> = None;
        for seed in config.seeds() {
            let (seed_res, seed_arms, seed_parity) = run_seed(config, seed, &harness);
            if measured_arms.is_empty() {
                measured_arms = seed_arms;
            }
            if parity_report.is_none() || seed_parity.requires_invalid_harness() {
                parity_report = Some(seed_parity);
            }
            seeds.push(seed_res);
        }

        let summary = summarize(config, &seeds);
        let parity = parity_report.unwrap_or_else(ParityReport::empty_ok);
        let verdict = if parity.requires_invalid_harness() {
            GateG2Verdict::InvalidHarness
        } else {
            summary.verdict
        };
        let pilot = config.quick || config.base.n_seeds < config.scientific_n_seeds;
        EventPropMatchReport {
            config_hash: config.hash_string(),
            protocol_version: config.protocol_version,
            seeds,
            mean_matched_eventprop: summary.mean_eventprop,
            variance_matched_eventprop: summary.var_eventprop,
            mean_matched_gradient: summary.mean_gradient,
            variance_matched_gradient: summary.var_gradient,
            mean_gap_closed_eventprop: summary.mean_gap,
            variance_gap_closed_eventprop: summary.var_gap,
            gap_closed_eventprop_lower_95: summary.gap_lcb,
            verdict,
            pilot,
            measured_arms,
            parity,
        }
    }

    /// Render a self-contained results note.
    pub fn render_markdown(report: &EventPropMatchReport, config: &EventPropMatchConfig) -> String {
        let mut md = String::new();
        md.push_str("# BINN matched-architecture EventProp H2H (C1-EVENTPROP)\n\n");
        md.push_str(
            "**Does not reopen protocol-v2:** hash `c1-118207fbc3eaba53` and every \
             G2 threshold remain unchanged. Does **not** mutate frozen \
             `c1-match-5dc6822e71229e9e`, `c1-dfa-*`, or `c1-rl-*`. This is \
             protocol **v28** with a fresh `c1-eventprop-*` hash. Mechanism: \
             **discrete EventProp-style spike-triggered adjoint** vs SuperSpike \
             BPTT on the recurrent dense-LIF matched coincidence forward \
             (rule-only; same architecture).\n\n",
        );
        md.push_str(&format!(
            "- schedule: **{}**\n\
             - config hash: `{}`\n\
             - protocol version: {}\n\
             - seeds: {}\n\
             - train/test: {}/{}\n\
             - hidden / epochs / β: {} / {} / {:.1}\n\
             - gradient lr (shared): {:.4}\n\
             - chance baseline: {:.1}\n\n",
            if report.pilot {
                "PILOT (development only — not a scientific verdict)"
            } else {
                "SCIENTIFIC"
            },
            report.config_hash,
            report.protocol_version,
            config.base.n_seeds,
            config.base.n_train,
            config.base.n_test,
            config.base.n_hidden,
            config.base.bptt_epochs,
            config.base.surrogate_beta,
            config.base.bptt_lr,
            config.chance_baseline,
        ));

        // The forward graph, recorded so a number can be read without opening
        // the source. Two of these four suites have always run on the recurrent
        // graph and two on the feed-forward one, and no report said which.
        md.push_str(&format!(
            "- forward graph: **{}**\n\n",
            config.forward.label()
        ));
        md.push_str("## Results\n\n");
        md.push_str(&format!(
            "| arm | mean accuracy | variance |\n\
             |---|---:|---:|\n\
             | `{MATCHED_EVENTPROP_LABEL}` (EventProp-style spike adjoint) | {:.4} | {:.6} |\n\
             | `{MATCHED_GRADIENT_LABEL}` (SuperSpike BPTT ceiling) | {:.4} | {:.6} |\n\n",
            report.mean_matched_eventprop,
            report.variance_matched_eventprop,
            report.mean_matched_gradient,
            report.variance_matched_gradient,
        ));
        md.push_str(&format!(
            "- `gap_closed_eventprop` mean: **{:.4}**  (var {:.6})\n\
             - lower 95% CB (z={:.2}): **{:.4}**  (needs > {:.2})\n\
             - accuracy floor (matched-eventprop ≥ {:.2}): {}\n\
             - harness validity (matched-gradient ≥ {:.2}): {}\n\
             - **verdict: {}**\n\n",
            report.mean_gap_closed_eventprop,
            report.variance_gap_closed_eventprop,
            config.base.g2_confidence_z,
            report.gap_closed_eventprop_lower_95,
            config.base.g2_min_gap_closed,
            config.base.g2_min_accuracy,
            if report.mean_matched_eventprop >= config.base.g2_min_accuracy {
                "met"
            } else {
                "not met"
            },
            config.base.g2_min_accuracy,
            if report.mean_matched_gradient >= config.base.g2_min_accuracy {
                "met"
            } else {
                "FAILED → INVALID_HARNESS"
            },
            report.verdict.as_str(),
        ));

        md.push_str("## Per-seed\n\n");
        md.push_str(
            "| seed | eventprop | gradient | gap_closed_eventprop |\n\
             |---:|---:|---:|---:|\n",
        );
        for s in &report.seeds {
            md.push_str(&format!(
                "| {} | {:.4} | {:.4} | {:.4} |\n",
                s.seed, s.matched_eventprop, s.matched_gradient, s.gap_closed_eventprop
            ));
        }

        md.push('\n');
        md.push_str(&BenchmarkHarness::render_budget_section(
            &report.measured_arms,
            &report.parity,
        ));
        md.push_str(
            "## Gate (unchanged thresholds)\n\n\
             Primary arm = EventProp. `gap_closed_eventprop = (matched_eventprop − 0.5) / \
             (matched_gradient − 0.5)`, clamped to [0,1]; seeds with \
             `(matched_gradient − 0.5) < g2_min_reference_gap` contribute \
             `closed = 0`. PASS requires gap LCB > 0.5 and mean matched-eventprop \
             ≥ 0.65; mean matched-gradient < 0.65 ⇒ INVALID_HARNESS.\n\n",
        );
        md.push_str(
            "## Honesty / approximations\n\n\
             - **Not neuromorphic HW.** CPU discrete-time simulation only.\n\
             - **Not textbook continuous EventProp.** Wunderlich & Pehle (2021) \
               adjoint is for hybrid continuous/discrete dynamics with exact jump \
               conditions. Here the forward is the same discrete hard-threshold \
               LIF as SuperSpike matched-arch; the reverse uses a **hard spike \
               gate** (adjoint jump only when `s_i[t]=1`, jump scale \
               `min(1/max(|I_eff|,ε), JUMP_MAX)` as a discrete stand-in for \
               continuous `1/|du/dt|`) — **not** SuperSpike’s soft `σ'(u)` at \
               every timestep.\n\
             - **Cold-start disclosure:** hard spike gating provides **no** \
               hidden-weight gradient on silent timesteps. Under the shared \
               matched init, networks that rarely spike cannot bootstrap the way \
               SuperSpike’s soft surrogate does; exact chance (0.5) is the \
               expected symptom when only the readout bias moves.\n\
             - **Rule-only H2H:** identical recurrent `MatchedArch` forward, \
               splits, seeds lineage, epochs, and lr as the SuperSpike ceiling; \
               only the backward credit rule differs.\n\
             - **Not a production-learner claim** (GC1-exempt `*_baseline.rs`).\n\n",
        );
        md.push_str(
            "## Reproduce\n\n\
             ```bash\n\
             cargo run --locked --release -p binn-lab --bin c1 -- --eventprop --quick\n\
             cargo run --locked --release -p binn-lab --bin c1 -- --eventprop --out results/c1_eventprop.md\n\
             ```\n",
        );
        md
    }
}

struct SummaryParts {
    mean_eventprop: f32,
    var_eventprop: f32,
    mean_gradient: f32,
    var_gradient: f32,
    mean_gap: f32,
    var_gap: f32,
    gap_lcb: f32,
    verdict: GateG2Verdict,
}

enum EventPropArmKind {
    EventProp,
    Gradient,
}

struct EventPropMatchArm<'a> {
    kind: EventPropArmKind,
    config: &'a EventPropMatchConfig,
    seed: u64,
    beta: f32,
    train: &'a [GradientExample],
    test: &'a [GradientExample],
}

impl BenchmarkArm for EventPropMatchArm<'_> {
    type Output = f32;

    fn label(&self) -> &str {
        match self.kind {
            EventPropArmKind::EventProp => MATCHED_EVENTPROP_LABEL,
            EventPropArmKind::Gradient => MATCHED_GRADIENT_LABEL,
        }
    }

    fn role(&self) -> ArmRole {
        match self.kind {
            EventPropArmKind::EventProp => ArmRole::Local,
            EventPropArmKind::Gradient => ArmRole::Reference,
        }
    }

    fn run(&mut self, budget_target: Option<BudgetTarget>) -> MeasuredArm<f32> {
        let epochs = budget_target
            .map(|t| t.train_epochs)
            .unwrap_or(self.config.base.bptt_epochs);
        let wall = Instant::now();
        let (acc, n_params) = match self.kind {
            EventPropArmKind::EventProp => {
                let mut m = MatchedEventProp::on(
                    self.config.forward,
                    self.config.base.n_hidden,
                    self.config.base.bptt_lr,
                    self.beta,
                    self.seed,
                );
                let n = m.n_params();
                (
                    m.train_and_evaluate(epochs, self.train, self.test).accuracy,
                    n,
                )
            }
            EventPropArmKind::Gradient => {
                let mut m = MatchedGradient::on(
                    self.config.forward,
                    self.config.base.n_hidden,
                    self.config.base.bptt_lr,
                    self.beta,
                    self.seed,
                );
                let n = m.n_params();
                (
                    m.train_and_evaluate(epochs, self.train, self.test).accuracy,
                    n,
                )
            }
        };
        let wall_secs = wall.elapsed().as_secs_f64();
        let work = WorkCounters {
            source_spikes: 0,
            synaptic_deliveries: (epochs * self.train.len() * REFERENCE_SEQUENCE_LEN) as u64,
            cell_updates: (epochs
                * self.train.len()
                * self.config.base.n_hidden
                * REFERENCE_SEQUENCE_LEN) as u64,
            plasticity_updates: (epochs * self.train.len() * n_params) as u64,
        };
        MeasuredArm {
            label: self.label().to_string(),
            role: self.role(),
            accuracy: acc,
            activity_sparsity: 1.0,
            n_cells: self.config.base.n_hidden + 2,
            n_params,
            train_epochs: epochs,
            work,
            wall_secs,
            peak_rss_bytes: 0,
            work_per_accuracy: safe_work_per_accuracy(work, acc),
            payload: acc,
        }
    }
}

fn run_seed(
    config: &EventPropMatchConfig,
    seed: u64,
    harness: &BenchmarkHarness,
) -> (
    EventPropMatchSeedResult,
    Vec<MeasuredArmSummary>,
    ParityReport,
) {
    let split = freeze_trials(&config.base, seed);
    let train = samples_to_gradient_examples(&split.train);
    let test = samples_to_gradient_examples(&split.test);
    let beta = if config.base.surrogate_beta > 0.0 {
        config.base.surrogate_beta
    } else {
        DEFAULT_MATCHED_BETA
    };

    let mut ep_arm = EventPropMatchArm {
        kind: EventPropArmKind::EventProp,
        config,
        seed,
        beta,
        train: &train,
        test: &test,
    };
    let mut grad_arm = EventPropMatchArm {
        kind: EventPropArmKind::Gradient,
        config,
        seed,
        beta,
        train: &train,
        test: &test,
    };
    let mut others: [&mut dyn BenchmarkArm<Output = f32>; 1] = [&mut grad_arm];
    let run = harness.run(&mut ep_arm, &mut others);
    let summaries = run.summaries();
    let parity = run.parity;
    let ep_acc = run.local.payload;
    let grad_acc = run.references[0].payload;

    let gap = gap_closed_matched(
        ep_acc,
        grad_acc,
        config.chance_baseline,
        config.base.g2_min_reference_gap,
    );
    let res = EventPropMatchSeedResult {
        seed,
        matched_eventprop: ep_acc,
        matched_gradient: grad_acc,
        gap_closed_eventprop: gap,
    };
    (res, summaries, parity)
}

fn summarize(config: &EventPropMatchConfig, seeds: &[EventPropMatchSeedResult]) -> SummaryParts {
    let eventprop: Vec<f32> = seeds.iter().map(|s| s.matched_eventprop).collect();
    let gradient: Vec<f32> = seeds.iter().map(|s| s.matched_gradient).collect();
    let gaps: Vec<f32> = seeds.iter().map(|s| s.gap_closed_eventprop).collect();
    let (mean_eventprop, var_eventprop) = mean_var(&eventprop);
    let (mean_gradient, var_gradient) = mean_var(&gradient);
    let (mean_gap, var_gap) = mean_var(&gaps);
    let n = gaps.len();
    let gap_lcb = if n > 1 {
        mean_gap - config.base.g2_confidence_z * (var_gap / n as f32).sqrt()
    } else {
        mean_gap
    };

    let verdict = decide_verdict(config, mean_eventprop, mean_gradient, gap_lcb);
    SummaryParts {
        mean_eventprop,
        var_eventprop,
        mean_gradient,
        var_gradient,
        mean_gap,
        var_gap,
        gap_lcb,
        verdict,
    }
}

/// Delegates to the single owner in [`crate::guards::decide_matched_verdict`].
///
/// This was one of four byte-identical copies, and all four shared the same
/// hole: they checked that the reference was not too *weak* and never that the
/// treatment had exceeded it. See that function for what the hole let through.
fn decide_verdict(
    config: &EventPropMatchConfig,
    mean_eventprop: f32,
    mean_gradient: f32,
    gap_lcb: f32,
) -> GateG2Verdict {
    crate::guards::decide_matched_verdict(
        mean_gradient,
        mean_eventprop,
        gap_lcb,
        config.chance_baseline,
        config.base.g2_min_accuracy,
        config.base.g2_min_gap_closed,
        config.quick || config.base.n_seeds < config.scientific_n_seeds,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eventprop_match_config::C1_EVENTPROP_PROTOCOL_VERSION;

    #[test]
    fn protocol_is_v28() {
        assert_eq!(C1_EVENTPROP_PROTOCOL_VERSION, 28);
        assert_eq!(EventPropMatchConfig::scientific().protocol_version, 28);
    }

    #[test]
    fn quick_run_is_finite_and_pilot() {
        let config = EventPropMatchConfig::quick();
        let mut runner = EventPropMatchRunner::new();
        let report = runner.run(&config);
        assert!(report.pilot);
        assert_eq!(report.verdict, GateG2Verdict::Pilot);
        assert!(report.mean_matched_eventprop.is_finite());
        assert!(report.mean_matched_gradient.is_finite());
        assert_eq!(report.seeds.len(), config.base.n_seeds);
    }
}
