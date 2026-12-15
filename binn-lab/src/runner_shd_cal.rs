//! SHD calibration / full-corpus runner (`c1-shd-cal-*` / `c1-shd-full-*`).
//!
//! Arms: broadcast ±1 three-factor, DFA, REINFORCE×frozen B (RL×B),
//! REINFORCE×learned B (`ShdRlLearnedFb`, protocol ≥ 30), and e-prop (p27/p30)
//! / SuperSpike BPTT (p29/p30) ceilings.
//! **Not Gate G2** — calibration bars only (chance = 1/20).

#![allow(clippy::if_same_then_else)]

use binn_data::{default_shd_dir, load_fixture, load_shd_split_capped, ShdSample, SHD_CHANCE};
use binn_learn::{
    shuffle_labels, ModulatorScale, ShdArmDiagnostics, ShdBroadcastPm1, ShdDfa, ShdEpropCeiling,
    ShdExample, ShdRlLearnedFb, ShdRlReinforceFb, ShdSuperSpikeCeiling, ShdTrainConfig,
    MODULATOR_PARITY_TOLERANCE, SHD_BROADCAST_PM1_LABEL, SHD_DFA_LABEL, SHD_EPROP_CEILING_LABEL,
    SHD_RL_LEARNED_FB_LABEL, SHD_RL_REINFORCE_FB_LABEL, SHD_SUPERSPIKE_CEILING_LABEL,
};

use crate::shd_cal_config::{
    ShdCalConfig, C1_SHD_CAL_PROTOCOL_VERSION_V30, C1_SHD_FULL_PROTOCOL_VERSION,
    C1_SHD_FULL_SCIENTIFIC_HASH,
};

/// Reference `ff+fixed` rate BPTT ceiling from `results/PAPER_RESULTS_TABLE.md:L118`.
pub const SHD_RATE_BPTT_CEILING_REF: f32 = 0.7062;
/// Reference `ff+fixed+attn` attention BPTT ceiling from `results/PAPER_RESULTS_TABLE.md:L116`.
pub const SHD_ATTN_BPTT_CEILING_REF: f32 = 0.8320;
/// Maximum permitted accuracy on shuffled-label negative controls.
const SHD_SHUFFLED_CONTROL_MAX: f32 = 0.075;
/// GC7 activity sparsity window.
const SHD_ACTIVITY_MIN: f32 = 0.001;
const SHD_ACTIVITY_MAX: f32 = 0.500;

/// Per-seed arm accuracies.
#[derive(Clone, Debug, PartialEq)]
pub struct ShdCalSeedResult {
    pub seed: u64,
    pub broadcast_pm1: f32,
    pub dfa: f32,
    pub rl_reinforce_fb: f32,
    /// REINFORCE×learned B when `include_rl_learned_fb`; else NaN.
    pub rl_learned_fb: f32,
    /// E-prop ceiling when `!include_superspike` or protocol 30; else NaN.
    pub eprop_ceiling: f32,
    /// SuperSpike BPTT ceiling when `include_superspike`; else NaN.
    pub superspike_ceiling: f32,
}

/// Aggregated per-arm diagnostics, spread, shuffled-label control, and kill verdict.
#[derive(Clone, Debug, PartialEq)]
pub struct ShdCalArmSummary {
    pub label: &'static str,
    pub mean_accuracy: f32,
    pub std_accuracy: f32,
    pub mean_activity: f32,
    /// Minimum distinct predicted classes observed across seeds (worst-case collapse guard).
    pub n_distinct_predicted: usize,
    /// Maximum majority-class prediction fraction observed across seeds.
    pub majority_pred_frac: f32,
    /// Mean fraction of negative input weights (`win < 0`) across seeds.
    pub neg_weight_frac: f32,
    /// Mean test accuracy when trained on shuffled labels (`NaN` if not run).
    pub shuffled_control_accuracy: f32,
    /// True if any preregistered protocol-30 kill criterion or GC7 degeneracy guard triggered.
    pub killed: bool,
    pub kill_reasons: Vec<String>,
}

/// Aggregated SHD calibration report.
#[derive(Clone, Debug, PartialEq)]
pub struct ShdCalReport {
    pub config_hash: String,
    pub protocol_version: u64,
    pub seeds: Vec<ShdCalSeedResult>,
    pub mean_broadcast_pm1: f32,
    pub mean_dfa: f32,
    pub mean_rl_reinforce_fb: f32,
    pub mean_rl_learned_fb: f32,
    pub mean_eprop_ceiling: f32,
    pub mean_superspike_ceiling: f32,
    pub std_broadcast_pm1: f32,
    pub std_dfa: f32,
    pub std_rl_reinforce_fb: f32,
    pub std_rl_learned_fb: f32,
    pub std_eprop_ceiling: f32,
    pub std_superspike_ceiling: f32,
    pub arm_summaries: Vec<ShdCalArmSummary>,
    pub rate_bptt_ceiling_ref: f32,
    pub attn_bptt_ceiling_ref: f32,
    pub chance_baseline: f32,
    pub n_in: usize,
    pub t: usize,
    pub n_classes: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub fixture: bool,
    pub pilot: bool,
    pub note: String,
    /// RMS of the DFA arm's realised hidden-layer modulator, pooled over seeds.
    pub dfa_modulator_rms: f32,
    /// RMS of the e-prop ceiling's realised hidden-layer modulator, pooled over seeds.
    pub eprop_modulator_rms: f32,
    /// Larger-over-smaller ratio of the two modulator RMS values.
    ///
    /// A ratio above [`MODULATOR_PARITY_TOLERANCE`] means the arms ran at
    /// materially different effective learning rates and the DFA-vs-ceiling
    /// comparison is not interpretable. Before the 2026-07-25 fix this ratio was
    /// ≈ 56 at `hidden = 128`, which is why the "ceiling" scored below the
    /// treatment at every width.
    pub modulator_rms_ratio: f32,
    /// True when a ceiling arm scored below the DFA treatment it is meant to bound.
    pub ceiling_inverted: bool,
}

#[derive(Default)]
struct ArmAccum {
    accs: Vec<f32>,
    diags: Vec<ShdArmDiagnostics>,
    shuffled_accs: Vec<f32>,
}

impl ArmAccum {
    fn push(&mut self, acc: f32, diag: ShdArmDiagnostics, shuffled: Option<f32>) {
        self.accs.push(acc);
        self.diags.push(diag);
        if let Some(s) = shuffled {
            self.shuffled_accs.push(s);
        }
    }

    fn summarize(
        &self,
        label: &'static str,
        ceiling_inverted: bool,
        modulator_rms_ratio: f32,
    ) -> ShdCalArmSummary {
        let mean_accuracy = mean(self.accs.iter().copied());
        let std_accuracy = std_dev(&self.accs, mean_accuracy);
        let mean_activity = mean(self.diags.iter().map(|d| d.mean_activity));
        let n_distinct_predicted = self
            .diags
            .iter()
            .map(|d| d.n_distinct_predicted)
            .min()
            .unwrap_or(0);
        let majority_pred_frac = self
            .diags
            .iter()
            .map(|d| d.majority_pred_frac)
            .fold(0.0f32, f32::max);
        let neg_weight_frac = mean(self.diags.iter().map(|d| d.neg_weight_frac));
        let shuffled_control_accuracy = if self.shuffled_accs.is_empty() {
            f32::NAN
        } else {
            mean(self.shuffled_accs.iter().copied())
        };

        let mut kill_reasons = Vec::new();
        if n_distinct_predicted <= 1 {
            kill_reasons.push(format!(
                "constant_predictor(distinct={n_distinct_predicted})"
            ));
        }
        if majority_pred_frac > 0.95 {
            kill_reasons.push(format!("majority_pred_frac({majority_pred_frac:.3}>0.95)"));
        }
        if !(SHD_ACTIVITY_MIN..=SHD_ACTIVITY_MAX).contains(&mean_activity) {
            kill_reasons.push(format!(
                "activity_out_of_band({mean_activity:.4} not in [{SHD_ACTIVITY_MIN},{SHD_ACTIVITY_MAX}])"
            ));
        }
        match label {
            SHD_BROADCAST_PM1_LABEL | SHD_RL_REINFORCE_FB_LABEL | SHD_RL_LEARNED_FB_LABEL => {
                if mean_accuracy < 0.10 {
                    kill_reasons.push(format!("rl_acc_below_kill_floor({mean_accuracy:.4}<0.10)"));
                }
            }
            SHD_DFA_LABEL | SHD_EPROP_CEILING_LABEL => {
                if mean_accuracy < 0.30 {
                    kill_reasons.push(format!("acc_below_kill_floor({mean_accuracy:.4}<0.30)"));
                }
                if ceiling_inverted {
                    kill_reasons.push("ceiling_inverted(eprop<dfa)".into());
                }
                if modulator_rms_ratio.is_finite()
                    && modulator_rms_ratio > MODULATOR_PARITY_TOLERANCE
                {
                    kill_reasons.push(format!(
                        "modulator_parity({modulator_rms_ratio:.2}>{MODULATOR_PARITY_TOLERANCE})"
                    ));
                }
            }
            _ => {}
        }
        if shuffled_control_accuracy.is_finite()
            && shuffled_control_accuracy > SHD_SHUFFLED_CONTROL_MAX
        {
            kill_reasons.push(format!(
                "shuffled_control({shuffled_control_accuracy:.4}>{SHD_SHUFFLED_CONTROL_MAX})"
            ));
        }
        let killed = !kill_reasons.is_empty();

        ShdCalArmSummary {
            label,
            mean_accuracy,
            std_accuracy,
            mean_activity,
            n_distinct_predicted,
            majority_pred_frac,
            neg_weight_frac,
            shuffled_control_accuracy,
            killed,
            kill_reasons,
        }
    }
}

#[derive(Default)]
pub struct ShdCalRunner;

impl ShdCalRunner {
    pub fn new() -> Self {
        Self
    }

    pub fn run(&mut self, config: &ShdCalConfig) -> Result<ShdCalReport, String> {
        let split = if config.use_fixture {
            load_fixture()?
        } else {
            let max_train = if config.max_train > 0 {
                Some(config.max_train)
            } else {
                None
            };
            let max_test = if config.max_test > 0 {
                Some(config.max_test)
            } else {
                None
            };
            load_shd_split_capped(&default_shd_dir(), max_train, max_test).map_err(|e| {
                format!(
                    "{e} (hint: use --shd-cal --quick for the CI fixture, or convert official SHD)"
                )
            })?
        };

        let mut train: Vec<ShdExample> = split.train.iter().map(to_example).collect();
        let mut test: Vec<ShdExample> = split.test.iter().map(to_example).collect();
        if config.max_train > 0 && train.len() > config.max_train {
            train.truncate(config.max_train);
        }
        if config.max_test > 0 && test.len() > config.max_test {
            test.truncate(config.max_test);
        }
        if train.is_empty() || test.is_empty() {
            return Err("SHD split empty after caps".into());
        }

        let cfg = ShdTrainConfig {
            hidden: config.shd_hidden,
            n_classes: split.n_classes,
            lr: config.shd_lr,
            beta: if config.base.surrogate_beta > 0.0 {
                config.base.surrogate_beta
            } else {
                5.0
            },
            epochs: config.shd_epochs,
        };

        let is_v30 = config.protocol_version == C1_SHD_CAL_PROTOCOL_VERSION_V30;
        let run_eprop = !config.include_superspike || is_v30;
        let run_superspike = config.include_superspike;

        let mut seeds = Vec::with_capacity(config.base.n_seeds);
        let mut dfa_modulator = ModulatorScale::new();
        let mut eprop_modulator = ModulatorScale::new();

        let mut acc_pm1 = ArmAccum::default();
        let mut acc_dfa = ArmAccum::default();
        let mut acc_rlb = ArmAccum::default();
        let mut acc_learned = ArmAccum::default();
        let mut acc_eprop = ArmAccum::default();
        let mut acc_ss = ArmAccum::default();

        for seed in config.seeds() {
            let shuffled_train = if config.run_shuffled_control {
                Some(shuffle_labels(&train, seed ^ 0x540F_F1E0))
            } else {
                None
            };

            let mut pm1 = ShdBroadcastPm1::new(&train[0], cfg, seed);
            let r_pm1 = pm1.train_and_evaluate(cfg.epochs, &train, &test);
            let shuf_pm1 = shuffled_train.as_ref().map(|st| {
                let mut m = ShdBroadcastPm1::new(&st[0], cfg, seed);
                m.train_and_evaluate(cfg.epochs, st, &test).accuracy
            });
            acc_pm1.push(r_pm1.accuracy, pm1.diagnostics(&test), shuf_pm1);

            let mut dfa = ShdDfa::new(&train[0], cfg, seed ^ 0xDFA);
            let r_dfa = dfa.train_and_evaluate(cfg.epochs, &train, &test);
            dfa_modulator.merge(&dfa.modulator_scale());
            let shuf_dfa = shuffled_train.as_ref().map(|st| {
                let mut m = ShdDfa::new(&st[0], cfg, seed ^ 0xDFA);
                m.train_and_evaluate(cfg.epochs, st, &test).accuracy
            });
            acc_dfa.push(r_dfa.accuracy, dfa.diagnostics(&test), shuf_dfa);

            let r_rlb = if config.include_rl_fb {
                let mut rlb = ShdRlReinforceFb::new(&train[0], cfg, seed ^ 0xF1B0);
                let acc = rlb.train_and_evaluate(cfg.epochs, &train, &test).accuracy;
                let shuf = shuffled_train.as_ref().map(|st| {
                    let mut m = ShdRlReinforceFb::new(&st[0], cfg, seed ^ 0xF1B0);
                    m.train_and_evaluate(cfg.epochs, st, &test).accuracy
                });
                acc_rlb.push(acc, rlb.diagnostics(&test), shuf);
                acc
            } else {
                f32::NAN
            };

            let r_learned = if config.include_rl_learned_fb {
                let mut learned = ShdRlLearnedFb::new(&train[0], cfg, seed ^ 0xF1B1);
                let acc = learned
                    .train_and_evaluate(cfg.epochs, &train, &test)
                    .accuracy;
                let shuf = shuffled_train.as_ref().map(|st| {
                    let mut m = ShdRlLearnedFb::new(&st[0], cfg, seed ^ 0xF1B1);
                    m.train_and_evaluate(cfg.epochs, st, &test).accuracy
                });
                acc_learned.push(acc, learned.diagnostics(&test), shuf);
                acc
            } else {
                f32::NAN
            };

            let r_ep = if run_eprop {
                let mut eprop = ShdEpropCeiling::new(&train[0], cfg, seed ^ 0xE940);
                let acc = eprop.train_and_evaluate(cfg.epochs, &train, &test).accuracy;
                eprop_modulator.merge(&eprop.modulator_scale());
                let shuf = shuffled_train.as_ref().map(|st| {
                    let mut m = ShdEpropCeiling::new(&st[0], cfg, seed ^ 0xE940);
                    m.train_and_evaluate(cfg.epochs, st, &test).accuracy
                });
                acc_eprop.push(acc, eprop.diagnostics(&test), shuf);
                acc
            } else {
                f32::NAN
            };

            let r_ss = if run_superspike {
                let mut ss = ShdSuperSpikeCeiling::new(&train[0], cfg, seed ^ 0x5055);
                let acc = ss.train_and_evaluate(cfg.epochs, &train, &test).accuracy;
                let shuf = shuffled_train.as_ref().map(|st| {
                    let mut m = ShdSuperSpikeCeiling::new(&st[0], cfg, seed ^ 0x5055);
                    m.train_and_evaluate(cfg.epochs, st, &test).accuracy
                });
                acc_ss.push(acc, ss.diagnostics(&test), shuf);
                acc
            } else {
                f32::NAN
            };

            seeds.push(ShdCalSeedResult {
                seed,
                broadcast_pm1: r_pm1.accuracy,
                dfa: r_dfa.accuracy,
                rl_reinforce_fb: r_rlb,
                rl_learned_fb: r_learned,
                eprop_ceiling: r_ep,
                superspike_ceiling: r_ss,
            });
        }

        let mean_broadcast_pm1 = mean(acc_pm1.accs.iter().copied());
        let std_broadcast_pm1 = std_dev(&acc_pm1.accs, mean_broadcast_pm1);
        let mean_dfa = mean(acc_dfa.accs.iter().copied());
        let std_dfa = std_dev(&acc_dfa.accs, mean_dfa);

        let (mean_rl_reinforce_fb, std_rl_reinforce_fb) = if config.include_rl_fb {
            let m = mean(acc_rlb.accs.iter().copied());
            (m, std_dev(&acc_rlb.accs, m))
        } else {
            (f32::NAN, f32::NAN)
        };
        let (mean_rl_learned_fb, std_rl_learned_fb) = if config.include_rl_learned_fb {
            let m = mean(acc_learned.accs.iter().copied());
            (m, std_dev(&acc_learned.accs, m))
        } else {
            (f32::NAN, f32::NAN)
        };
        let (mean_eprop_ceiling, std_eprop_ceiling) = if run_eprop {
            let m = mean(acc_eprop.accs.iter().copied());
            (m, std_dev(&acc_eprop.accs, m))
        } else {
            (f32::NAN, f32::NAN)
        };
        let (mean_superspike_ceiling, std_superspike_ceiling) = if run_superspike {
            let m = mean(acc_ss.accs.iter().copied());
            (m, std_dev(&acc_ss.accs, m))
        } else {
            (f32::NAN, f32::NAN)
        };

        let pilot =
            config.quick || config.base.n_seeds < config.scientific_n_seeds || split.fixture;
        let note = if split.fixture {
            "FIXTURE / smoke data — not a full-SHD scientific calibration. \
             Fetch official SHD and convert offline (see data/shd/README.md)."
                .into()
        } else if is_v30 {
            format!(
                "Protocol-30 calibrated SHD suite (n_train={}, n_test={}): centered readout & \
                 modulators, causal RunningMeanBaseline rewards, per-row zero-mean RMS homeostasis, \
                 ShdRlLearnedFb, GC7 diagnostics, and shuffled-label controls. Feed-forward ShdArch \
                 only (no W_rec, ALIF, or temporal attention). Not Gate G2.",
                train.len(),
                test.len(),
            )
        } else if config.protocol_version == C1_SHD_FULL_PROTOCOL_VERSION
            && config.max_train == 0
            && config.max_test == 0
        {
            format!(
                "Full official SHD splits (n_train={}, n_test={}; uncapped). \
                 Ceiling = true SuperSpike reverse-mode BPTT on feed-forward hard-reset LIF. \
                 Calibration / software-harness only — not Gate G2, not neuromorphic SOTA.",
                train.len(),
                test.len(),
            )
        } else if config.include_superspike {
            format!(
                "SHD cache loaded; evaluation uses capped subsets \
                 (n_train={}, n_test={}; caps max_train={}, max_test={}). \
                 Protocol-29 SuperSpike path (subset). Ceiling = true SuperSpike BPTT; \
                 not full-corpus SOTA under caps. Not Gate G2.",
                train.len(),
                test.len(),
                config.max_train,
                config.max_test,
            )
        } else {
            format!(
                "Full SHD cache loaded; evaluation uses capped subsets \
                 (n_train={}, n_test={}; caps max_train={}, max_test={}). \
                 Calibration only — not full-corpus SOTA. Ceiling = true e-prop; \
                 see protocol-29 `c1-shd-full-*` for SuperSpike BPTT on full splits.",
                train.len(),
                test.len(),
                config.max_train,
                config.max_test,
            )
        };

        let modulator_rms_ratio = ModulatorScale::ratio(&dfa_modulator, &eprop_modulator);
        let eprop_inverted = mean_eprop_ceiling.is_finite() && mean_eprop_ceiling < mean_dfa;
        let ss_inverted = mean_superspike_ceiling.is_finite() && mean_superspike_ceiling < mean_dfa;
        let ceiling_inverted = eprop_inverted || ss_inverted;

        let mut arm_summaries = Vec::new();
        arm_summaries.push(acc_pm1.summarize(SHD_BROADCAST_PM1_LABEL, false, modulator_rms_ratio));
        arm_summaries.push(acc_dfa.summarize(SHD_DFA_LABEL, eprop_inverted, modulator_rms_ratio));
        if config.include_rl_fb {
            arm_summaries.push(acc_rlb.summarize(
                SHD_RL_REINFORCE_FB_LABEL,
                false,
                modulator_rms_ratio,
            ));
        }
        if config.include_rl_learned_fb {
            arm_summaries.push(acc_learned.summarize(
                SHD_RL_LEARNED_FB_LABEL,
                false,
                modulator_rms_ratio,
            ));
        }
        if run_eprop {
            arm_summaries.push(acc_eprop.summarize(
                SHD_EPROP_CEILING_LABEL,
                eprop_inverted,
                modulator_rms_ratio,
            ));
        }
        if run_superspike {
            arm_summaries.push(acc_ss.summarize(
                SHD_SUPERSPIKE_CEILING_LABEL,
                ss_inverted,
                modulator_rms_ratio,
            ));
        }

        Ok(ShdCalReport {
            config_hash: config.hash_string(),
            protocol_version: config.protocol_version,
            seeds,
            mean_broadcast_pm1,
            mean_dfa,
            mean_rl_reinforce_fb,
            mean_rl_learned_fb,
            mean_eprop_ceiling,
            mean_superspike_ceiling,
            std_broadcast_pm1,
            std_dfa,
            std_rl_reinforce_fb,
            std_rl_learned_fb,
            std_eprop_ceiling,
            std_superspike_ceiling,
            arm_summaries,
            rate_bptt_ceiling_ref: SHD_RATE_BPTT_CEILING_REF,
            attn_bptt_ceiling_ref: SHD_ATTN_BPTT_CEILING_REF,
            chance_baseline: config.chance_baseline,
            n_in: split.n_in,
            t: split.t,
            n_classes: split.n_classes,
            n_train: train.len(),
            n_test: test.len(),
            fixture: split.fixture,
            pilot,
            note,
            dfa_modulator_rms: dfa_modulator.rms(),
            eprop_modulator_rms: eprop_modulator.rms(),
            modulator_rms_ratio,
            ceiling_inverted,
        })
    }

    pub fn render_markdown(report: &ShdCalReport, config: &ShdCalConfig) -> String {
        let mut md = String::new();
        let title = if config.protocol_version == C1_SHD_CAL_PROTOCOL_VERSION_V30 {
            "# BINN SHD Protocol-30 Calibrated Local Arms (C1-SHD-CAL-V30)\n\n"
        } else if config.protocol_version == C1_SHD_FULL_PROTOCOL_VERSION {
            "# BINN SHD full-corpus + SuperSpike ceiling (C1-SHD-FULL)\n\n"
        } else {
            "# BINN SHD calibration (C1-SHD-CAL)\n\n"
        };
        md.push_str(title);
        md.push_str(
            "**claim_axis:** Standard-benchmark calibration\n\
             **object_under_test:** Multiclass passthrough-spike LIF under local credit rules\n\
             **may_claim:** Software-harness calibration vs chance (1/20) with disclosed ceiling\n\
             **must_not_claim:** Gate G2; neuromorphic SOTA; Zenke SuperSpike drop-in on recurrent nets; \
             “local learning impossible”; overnight p27 e-prop ceiling reinterpretation; \
             proto-135 5-class sweep mix-in\n\n",
        );
        md.push_str(&format!(
            "- schedule: **{}**\n\
             - config hash: `{}`\n\
             - protocol version: {}\n\
             - seeds: {}\n\
             - dims: N_IN={}, T={}, n_classes={} (chance={:.4})\n\
             - subset: n_train={}, n_test={} (caps max_train={}, max_test={}; 0=uncapped)\n\
             - hidden / epochs / lr: {} / {} / {:.4}\n\
             - fixture: {}\n\
             - note: {}\n\n",
            if report.pilot {
                "PILOT (development / fixture — not a scientific SHD verdict)"
            } else {
                "SCIENTIFIC"
            },
            report.config_hash,
            report.protocol_version,
            config.base.n_seeds,
            report.n_in,
            report.t,
            report.n_classes,
            report.chance_baseline,
            report.n_train,
            report.n_test,
            config.max_train,
            config.max_test,
            config.shd_hidden,
            config.shd_epochs,
            config.shd_lr,
            report.fixture,
            report.note,
        ));

        md.push_str("## Results (GC7 Diagnostics & Kill Criteria)\n\n");
        md.push_str(
            "| arm | mean ± std | mean_activity | distinct_preds | majority_frac | neg_w_frac | shuffled_ctrl | status |\n\
             |---|---:|---:|---:|---:|---:|---:|---|\n",
        );
        for arm in &report.arm_summaries {
            let shuf = if arm.shuffled_control_accuracy.is_finite() {
                format!("{:.4}", arm.shuffled_control_accuracy)
            } else {
                "—".into()
            };
            let status = if arm.killed {
                format!("KILLED ({})", arm.kill_reasons.join("; "))
            } else {
                "HEALTHY".into()
            };
            md.push_str(&format!(
                "| `{}` | {:.4} ± {:.4} | {:.4} | {} | {:.4} | {:.4} | {} | {} |\n",
                arm.label,
                arm.mean_accuracy,
                arm.std_accuracy,
                arm.mean_activity,
                arm.n_distinct_predicted,
                arm.majority_pred_frac,
                arm.neg_weight_frac,
                shuf,
                status,
            ));
        }
        md.push_str(&format!(
            "| chance (1/20) | {:.4} | — | — | — | — | — | reference |\n\
             | `ff+fixed` rate BPTT ceiling (PAPER_RESULTS_TABLE) | {:.4} | — | — | — | — | — | external ceiling |\n\
             | `ff+fixed+attn` attention BPTT ceiling (PAPER_RESULTS_TABLE) | {:.4} | — | — | — | — | — | external ceiling |\n\n",
            SHD_CHANCE, report.rate_bptt_ceiling_ref, report.attn_bptt_ceiling_ref,
        ));

        md.push_str(
            "**Architectural gap disclosure:** `ShdArch` is a feed-forward hard-reset LIF network \
             (no recurrent `W_rec`, no adaptive threshold ALIF, no temporal attention). The \
             `0.7062` (`ff+fixed`) and `0.8320` (`ff+fixed+attn`) BPTT ceilings come from the \
             400-epoch `d32/L4` reference program (`results/PAPER_RESULTS_TABLE.md:L116-L118`).\n\n",
        );

        md.push_str("## Per-seed\n\n");
        if config.protocol_version == C1_SHD_CAL_PROTOCOL_VERSION_V30 {
            md.push_str(
                "| seed | broadcast_pm1 | dfa | rl_reinforce_fb | rl_learned_fb | eprop_ceiling | superspike_ceiling |\n\
                 |---:|---:|---:|---:|---:|---:|---:|\n",
            );
            for s in &report.seeds {
                md.push_str(&format!(
                    "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
                    s.seed,
                    s.broadcast_pm1,
                    s.dfa,
                    s.rl_reinforce_fb,
                    s.rl_learned_fb,
                    s.eprop_ceiling,
                    s.superspike_ceiling
                ));
            }
        } else if config.include_superspike {
            if config.include_rl_fb {
                md.push_str(
                    "| seed | broadcast_pm1 | dfa | rl_reinforce_fb | superspike_ceiling |\n\
                     |---:|---:|---:|---:|---:|\n",
                );
                for s in &report.seeds {
                    md.push_str(&format!(
                        "| {} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
                        s.seed, s.broadcast_pm1, s.dfa, s.rl_reinforce_fb, s.superspike_ceiling
                    ));
                }
            } else {
                md.push_str(
                    "| seed | broadcast_pm1 | dfa | superspike_ceiling |\n\
                     |---:|---:|---:|---:|\n",
                );
                for s in &report.seeds {
                    md.push_str(&format!(
                        "| {} | {:.4} | {:.4} | {:.4} |\n",
                        s.seed, s.broadcast_pm1, s.dfa, s.superspike_ceiling
                    ));
                }
            }
        } else if config.include_rl_fb {
            md.push_str(
                "| seed | broadcast_pm1 | dfa | rl_reinforce_fb | eprop_ceiling |\n\
                 |---:|---:|---:|---:|---:|\n",
            );
            for s in &report.seeds {
                md.push_str(&format!(
                    "| {} | {:.4} | {:.4} | {:.4} | {:.4} |\n",
                    s.seed, s.broadcast_pm1, s.dfa, s.rl_reinforce_fb, s.eprop_ceiling
                ));
            }
        } else {
            md.push_str(
                "| seed | broadcast_pm1 | dfa | eprop_ceiling |\n\
                 |---:|---:|---:|---:|\n",
            );
            for s in &report.seeds {
                md.push_str(&format!(
                    "| {} | {:.4} | {:.4} | {:.4} |\n",
                    s.seed, s.broadcast_pm1, s.dfa, s.eprop_ceiling
                ));
            }
        }

        let repro = if config.protocol_version == C1_SHD_CAL_PROTOCOL_VERSION_V30 {
            if config.quick {
                format!(
                    "cargo run --locked --release -p binn-lab --bin c1 -- --shd-v30 --quick \\\n\
                       --out results/c1_shd_v30_quick.md\n\
                     # hash: {}",
                    config.hash_string()
                )
            } else {
                format!(
                    "cargo run --locked --release -p binn-lab --bin c1 -- --shd-v30 \\\n\
                       --out results/c1_shd_v30.md\n\
                     # hash: {}",
                    config.hash_string()
                )
            }
        } else if config.protocol_version == C1_SHD_FULL_PROTOCOL_VERSION {
            if config.quick {
                "cargo run --locked --release -p binn-lab --bin c1 -- --shd-full --quick \\\n\
                   --out results/c1_shd_full_quick.md"
                    .to_string()
            } else if config.max_train > 0 {
                format!(
                    "cargo run --locked --release -p binn-lab --bin c1 -- --shd-full --smoke \\\n\
                       --out results/c1_shd_full_smoke.md\n\
                     # hash: {}",
                    config.hash_string()
                )
            } else {
                format!(
                    "cargo run --locked --release -p binn-lab --bin c1 -- --shd-full \\\n\
                       --out results/c1_shd_full.md\n\
                     # hash: {} (frozen scientific: {C1_SHD_FULL_SCIENTIFIC_HASH})",
                    config.hash_string()
                )
            }
        } else {
            let hidden = config.shd_hidden;
            format!(
                "cargo run --locked --release -p binn-lab --bin c1 -- --shd-cal \\\n\
                   --shd-hidden {hidden} \\\n\
                   --out results/c1_shd_h{hidden}.md\n\
                 # equivalent: --config-hash {}",
                config.hash_string()
            )
        };
        md.push_str(&format!(
            "\n## Reproduce\n\n\
             ```bash\n\
             # Rust SHD convert (no Python / h5py):\n\
             PKG_CONFIG_PATH=\"$(brew --prefix hdf5)/lib/pkgconfig:${{PKG_CONFIG_PATH:-}}\" \\\n\
               cargo run --locked --release -p binn-data --features shd-convert --bin convert-shd -- \\\n\
                 --cache-dir data/shd\n\
             {repro}\n\
             ```\n"
        ));

        // ---- Ceiling health ----
        md.push_str("\n## Ceiling health\n\n");
        md.push_str(&format!(
            "| Quantity | Value |\n|---|---:|\n\
             | DFA hidden-modulator RMS | {:.4e} |\n\
             | E-prop hidden-modulator RMS | {:.4e} |\n\
             | RMS ratio (larger / smaller) | {:.2} |\n\
             | Parity tolerance | {MODULATOR_PARITY_TOLERANCE:.2} |\n\n",
            report.dfa_modulator_rms, report.eprop_modulator_rms, report.modulator_rms_ratio,
        ));
        if report.modulator_rms_ratio > MODULATOR_PARITY_TOLERANCE {
            md.push_str(&format!(
                "> **MODULATOR-SCALE MISMATCH.** The DFA arm and the ceiling apply hidden-layer \
                 updates differing by {:.1}× in magnitude at a shared learning rate \
                 (lr = {:.4}). The comparison measures effective step size, not \
                 credit-assignment quality, and must not be reported as a ceiling result.\n\n",
                report.modulator_rms_ratio, config.shd_lr,
            ));
        }
        if report.ceiling_inverted {
            md.push_str(&format!(
                "> **CEILING INVERTED.** A ceiling arm (e-prop={:.4}, superspike={:.4}) scored \
                 below the DFA treatment ({:.4}) it is meant to bound. A ceiling below its own \
                 treatment invalidates the comparison; do not cite a DFA-vs-ceiling conclusion \
                 from this run.\n\n",
                report.mean_eprop_ceiling, report.mean_superspike_ceiling, report.mean_dfa,
            ));
        }

        md.push_str(
            "\n## Non-claims\n\n\
             - **Not Gate G2** and does not reopen `c1-118207fbc3eaba53`.\n\
             - **Not** overnight capped p27 (`c1-shd-cal-eb3cb5d93417a638` / h256) remassage.\n\
             - **Not** proto-135 5-class exploratory sweep.\n\
             - **Not** neuromorphic hardware SOTA without compute / substrate disclosure.\n\
             - SuperSpike here = feed-forward reverse-mode BPTT with SuperSpike surrogate — \
               disclose wall time and feasibility; do not claim biology.\n",
        );
        md
    }
}

fn to_example(s: &ShdSample) -> ShdExample {
    ShdExample {
        frames: s.frames.clone(),
        t: s.t,
        n_in: s.n_in,
        label: s.label,
    }
}

fn mean(iter: impl Iterator<Item = f32>) -> f32 {
    let v: Vec<f32> = iter.collect();
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f32>() / v.len() as f32
    }
}

fn std_dev(values: &[f32], mean: f32) -> f32 {
    if values.len() < 2 {
        return 0.0;
    }
    let var = values
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / (values.len() as f32 - 1.0);
    var.max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol30_quick_runner_reports_all_six_arms_and_gc7_diagnostics() {
        let cfg = ShdCalConfig::quick_v30();
        let mut runner = ShdCalRunner::new();
        let report = runner.run(&cfg).expect("quick_v30 fixture run succeeds");
        assert_eq!(report.protocol_version, C1_SHD_CAL_PROTOCOL_VERSION_V30);
        assert_eq!(report.seeds.len(), cfg.base.n_seeds);
        assert!(report.mean_rl_learned_fb.is_finite());
        assert!(report.std_rl_learned_fb.is_finite());
        assert_eq!(report.arm_summaries.len(), 6);

        let labels: Vec<&str> = report.arm_summaries.iter().map(|a| a.label).collect();
        assert!(labels.contains(&SHD_BROADCAST_PM1_LABEL));
        assert!(labels.contains(&SHD_DFA_LABEL));
        assert!(labels.contains(&SHD_RL_REINFORCE_FB_LABEL));
        assert!(labels.contains(&SHD_RL_LEARNED_FB_LABEL));
        assert!(labels.contains(&SHD_EPROP_CEILING_LABEL));
        assert!(labels.contains(&SHD_SUPERSPIKE_CEILING_LABEL));

        for arm in &report.arm_summaries {
            assert!(arm.mean_activity.is_finite());
            assert!(arm.majority_pred_frac.is_finite());
            assert!(arm.neg_weight_frac.is_finite());
            assert!(
                arm.shuffled_control_accuracy.is_finite(),
                "{} missing shuffled_control_accuracy",
                arm.label
            );
        }

        let md = ShdCalRunner::render_markdown(&report, &cfg);
        assert!(md.contains(SHD_RL_LEARNED_FB_LABEL));
        assert!(md.contains("0.7062"));
        assert!(md.contains("0.8320"));
        assert!(md.contains("mean_activity"));
        assert!(md.contains("shuffled_ctrl"));
    }
}
