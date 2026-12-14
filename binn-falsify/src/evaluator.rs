//! Automated statistical falsification evaluator (`FalsificationEvaluator`).
//!
//! Computes deterministic paired bootstrap confidence intervals for every
//! control arm against the matched-seed baseline, checks shuffled-label
//! negative controls against the chance confidence bound, and automatically
//! downgrades gate verdicts to [`AuditStatus::InvalidHarness`] or
//! [`AuditStatus::Falsified`] when statistical bounds are violated.

use binn_core::Rng;
use binn_lab::Z_95;

use crate::adapter::{GateAdapter, RawGateVerdict, SeedObservation};
use crate::manifest::{ControlFamily, ControlId, GateId};

const MATCH_EPS: f32 = 1e-6;

/// Final post-falsification audit status for a gate or combined audit bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditStatus {
    /// Gate passed and cleared all negative controls and mechanistic ablations.
    Pass,
    /// Quick / underpowered PILOT run with no negative-control violations.
    Pilot,
    /// Gate failed its raw scientific threshold without harness leakage.
    Fail,
    /// Mechanistic claim falsified (e.g. frozen weights matched trained arm, or
    /// ablated arm matched/beat a claiming-PASS full model).
    Falsified,
    /// Harness invalid (e.g. shuffled labels exceeded the chance confidence
    /// interval, indicating label leakage or evaluation bug).
    InvalidHarness,
}

impl AuditStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Pilot => "PILOT",
            Self::Fail => "FAIL",
            Self::Falsified => "FALSIFIED",
            Self::InvalidHarness => "INVALID_HARNESS",
        }
    }

    /// Severity rank for combining multiple gate statuses into one bundle status.
    pub const fn severity(self) -> u8 {
        match self {
            Self::Pass => 0,
            Self::Pilot => 1,
            Self::Fail => 2,
            Self::Falsified => 3,
            Self::InvalidHarness => 4,
        }
    }
}

/// Deterministic paired bootstrap summary over `delta_i = baseline_i - control_i`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairedInterval {
    pub mean_delta: f32,
    pub std_error: f32,
    pub ci_low: f32,
    pub ci_high: f32,
    pub n_seeds: usize,
    pub bootstrap_resamples: usize,
}

/// Per-seed paired baseline vs control outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct PairedSeedOutcome {
    pub seed: u64,
    pub baseline: f32,
    pub control: f32,
    pub delta: f32,
    pub control_secondary: Option<f32>,
    pub n_eval_samples: usize,
}

/// Statistical audit result for a single control arm on a single gate.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlAuditResult {
    pub control: ControlId,
    pub family: ControlFamily,
    pub baseline_mean: f32,
    pub control_mean: f32,
    pub paired_ci: PairedInterval,
    /// Upper bound of the chance confidence interval (populated for `ShuffledLabels`).
    pub chance_upper_bound: Option<f32>,
    /// True when this control arm cleared its falsification check.
    pub passed: bool,
    /// True when an ablated arm matched or beat the full baseline model.
    pub claim_flagged: bool,
    /// Human-readable reason if this control failed or flagged a claim.
    pub note: Option<String>,
    pub per_seed: Vec<PairedSeedOutcome>,
}

/// Complete falsification audit report for one gate.
#[derive(Clone, Debug, PartialEq)]
pub struct GateAuditReport {
    pub gate: GateId,
    pub name: String,
    pub config_hash: String,
    pub primary_metric_name: String,
    pub chance_level: f32,
    pub quick: bool,
    pub raw_verdict: RawGateVerdict,
    pub audit_status: AuditStatus,
    pub downgrade_reasons: Vec<String>,
    pub baseline_mean: f32,
    pub baseline_seeds: Vec<SeedObservation>,
    pub controls: Vec<ControlAuditResult>,
}

/// Automated statistical evaluator for gate falsification audits.
#[derive(Clone, Debug)]
pub struct FalsificationEvaluator {
    pub bootstrap_resamples: usize,
    pub alpha: f64,
}

impl Default for FalsificationEvaluator {
    fn default() -> Self {
        Self {
            bootstrap_resamples: 1000,
            alpha: 0.05,
        }
    }
}

impl FalsificationEvaluator {
    pub fn new(bootstrap_resamples: usize, alpha: f64) -> Self {
        assert!(
            bootstrap_resamples > 0,
            "bootstrap_resamples must be positive"
        );
        assert!((0.0..1.0).contains(&alpha), "alpha must be in (0, 1)");
        Self {
            bootstrap_resamples,
            alpha,
        }
    }

    /// Execute baseline + all requested controls on paired seeds and evaluate
    /// automated falsification verdicts.
    pub fn evaluate_gate(
        &self,
        adapter: &dyn GateAdapter,
        controls: &[ControlId],
    ) -> GateAuditReport {
        let seeds = adapter.seeds();
        let baseline_seeds: Vec<SeedObservation> =
            seeds.iter().map(|&s| adapter.run_seed(s, None)).collect();
        let raw_verdict = adapter.raw_verdict(&baseline_seeds);
        let baseline_mean = mean_slice(
            &baseline_seeds
                .iter()
                .map(|o| o.primary_metric)
                .collect::<Vec<_>>(),
        );
        let chance = adapter.chance_level();

        let mut control_results = Vec::with_capacity(controls.len());
        let mut downgrade_reasons: Vec<String> = Vec::new();
        let mut invalid_harness = false;
        let mut falsified = false;

        for &ctrl in controls {
            let ctrl_obs: Vec<SeedObservation> = seeds
                .iter()
                .map(|&s| adapter.run_seed(s, Some(ctrl)))
                .collect();

            let mut per_seed = Vec::with_capacity(seeds.len());
            let mut deltas = Vec::with_capacity(seeds.len());
            let mut total_eval_samples = 0usize;

            for (base, c_obs) in baseline_seeds.iter().zip(ctrl_obs.iter()) {
                let delta = base.primary_metric - c_obs.primary_metric;
                deltas.push(delta);
                total_eval_samples = total_eval_samples.saturating_add(c_obs.n_eval_samples);
                per_seed.push(PairedSeedOutcome {
                    seed: base.seed,
                    baseline: base.primary_metric,
                    control: c_obs.primary_metric,
                    delta,
                    control_secondary: c_obs.secondary_metric,
                    n_eval_samples: c_obs.n_eval_samples,
                });
            }

            let control_mean = mean_slice(
                &ctrl_obs
                    .iter()
                    .map(|o| o.primary_metric)
                    .collect::<Vec<_>>(),
            );
            let seed_mix = (adapter.gate_id() as u64) << 32 | (ctrl as u64);
            let paired_ci = paired_bootstrap_ci(
                &deltas,
                self.bootstrap_resamples,
                self.alpha,
                0xFA15_1F1E_0000_0001u64 ^ seed_mix,
            );

            let (chance_upper_bound, passed, claim_flagged, note) = match ctrl {
                ControlId::ShuffledLabels => {
                    let upper = chance_upper_bound_95(chance, total_eval_samples);
                    if control_mean > upper {
                        invalid_harness = true;
                        let msg = format!(
                            "shuffled-labels mean ({control_mean:.4}) exceeded 95% chance upper bound ({upper:.4}, chance={chance:.4}, n={total_eval_samples})"
                        );
                        downgrade_reasons.push(msg.clone());
                        (Some(upper), false, true, Some(msg))
                    } else {
                        (Some(upper), true, false, None)
                    }
                }
                ControlId::FrozenWeights => {
                    let matched_or_beat =
                        control_mean + MATCH_EPS >= baseline_mean || paired_ci.ci_low <= 0.0;
                    if matched_or_beat {
                        falsified = true;
                        let msg = format!(
                            "frozen-weights ({control_mean:.4}) matched or beat trained baseline ({baseline_mean:.4}); paired Δ={:.4} 95% CI [{:.4}, {:.4}]",
                            paired_ci.mean_delta, paired_ci.ci_low, paired_ci.ci_high
                        );
                        downgrade_reasons.push(msg.clone());
                        (None, false, true, Some(msg))
                    } else {
                        (None, true, false, None)
                    }
                }
                ControlId::NonlinearDendrite => {
                    // Mechanistic enhancement arm: report paired contrast without
                    // penalizing if nonlinear plateau improves over linear baseline.
                    let note = if control_mean > baseline_mean + MATCH_EPS {
                        Some(format!(
                            "nonlinear-dendrite ({control_mean:.4}) improved over linear baseline ({baseline_mean:.4})"
                        ))
                    } else {
                        None
                    };
                    (None, true, false, note)
                }
                _ => {
                    // Mechanistic ablations: flag if ablated arm matches or beats full model.
                    let ablated_matches_or_beats = control_mean + MATCH_EPS >= baseline_mean;
                    if ablated_matches_or_beats {
                        let msg = format!(
                            "{} ablation ({control_mean:.4}) matched or beat full model ({baseline_mean:.4}); paired Δ={:.4} 95% CI [{:.4}, {:.4}]",
                            ctrl.as_str(),
                            paired_ci.mean_delta,
                            paired_ci.ci_low,
                            paired_ci.ci_high
                        );
                        if raw_verdict == RawGateVerdict::Pass {
                            falsified = true;
                            downgrade_reasons.push(msg.clone());
                        }
                        (None, false, true, Some(msg))
                    } else {
                        (None, true, false, None)
                    }
                }
            };

            control_results.push(ControlAuditResult {
                control: ctrl,
                family: ctrl.family(),
                baseline_mean,
                control_mean,
                paired_ci,
                chance_upper_bound,
                passed,
                claim_flagged,
                note,
                per_seed,
            });
        }

        let audit_status = if invalid_harness {
            AuditStatus::InvalidHarness
        } else if falsified {
            AuditStatus::Falsified
        } else {
            match raw_verdict {
                RawGateVerdict::Pass => AuditStatus::Pass,
                RawGateVerdict::Pilot => AuditStatus::Pilot,
                RawGateVerdict::Fail => AuditStatus::Fail,
            }
        };

        GateAuditReport {
            gate: adapter.gate_id(),
            name: adapter.name().to_string(),
            config_hash: adapter.config_hash(),
            primary_metric_name: adapter.primary_metric_name().to_string(),
            chance_level: chance,
            quick: adapter.is_quick(),
            raw_verdict,
            audit_status,
            downgrade_reasons,
            baseline_mean,
            baseline_seeds,
            controls: control_results,
        }
    }
}

/// Two-sided 95% binomial normal-approximation upper bound for chance accuracy
/// across `n_samples` total evaluations.
pub fn chance_upper_bound_95(chance: f32, n_samples: usize) -> f32 {
    let p = chance.clamp(0.0, 1.0);
    let n = n_samples.max(1) as f32;
    let se = (p * (1.0 - p) / n).sqrt();
    (p + Z_95 * se).min(1.0)
}

/// Deterministic paired bootstrap percentile confidence interval over `deltas`.
pub fn paired_bootstrap_ci(
    deltas: &[f32],
    resamples: usize,
    alpha: f64,
    seed: u64,
) -> PairedInterval {
    let n = deltas.len();
    if n == 0 {
        return PairedInterval {
            mean_delta: 0.0,
            std_error: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            n_seeds: 0,
            bootstrap_resamples: resamples,
        };
    }
    let mean_delta = mean_slice(deltas);
    let std_error = if n > 1 {
        let var = deltas
            .iter()
            .map(|&d| {
                let diff = d - mean_delta;
                diff * diff
            })
            .sum::<f32>()
            / (n - 1) as f32;
        (var / n as f32).sqrt()
    } else {
        0.0
    };

    if n == 1 {
        return PairedInterval {
            mean_delta,
            std_error: 0.0,
            ci_low: mean_delta,
            ci_high: mean_delta,
            n_seeds: 1,
            bootstrap_resamples: resamples,
        };
    }

    let mut rng = Rng::new(seed);
    let mut boot_means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut sum = 0.0f32;
        for _ in 0..n {
            let idx = rng.gen_index(n);
            sum += deltas[idx];
        }
        boot_means.push(sum / n as f32);
    }
    boot_means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let low_idx = ((alpha / 2.0) * (resamples.saturating_sub(1) as f64)).floor() as usize;
    let high_idx = ((1.0 - alpha / 2.0) * (resamples.saturating_sub(1) as f64)).ceil() as usize;
    let ci_low = boot_means[low_idx.min(resamples - 1)];
    let ci_high = boot_means[high_idx.min(resamples - 1)];

    PairedInterval {
        mean_delta,
        std_error,
        ci_low,
        ci_high,
        n_seeds: n,
        bootstrap_resamples: resamples,
    }
}

fn mean_slice(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f32>() / xs.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SyntheticAdapter {
        baseline_acc: f32,
        shuffled_acc: f32,
        frozen_acc: f32,
        ablated_acc: f32,
    }

    impl GateAdapter for SyntheticAdapter {
        fn gate_id(&self) -> GateId {
            GateId::G2
        }

        fn name(&self) -> &'static str {
            "Synthetic Test Harness"
        }

        fn config_hash(&self) -> String {
            "synthetic-0000000000000001".into()
        }

        fn seeds(&self) -> Vec<u64> {
            vec![1, 2, 3, 4, 5]
        }

        fn chance_level(&self) -> f32 {
            0.5
        }

        fn primary_metric_name(&self) -> &'static str {
            "accuracy"
        }

        fn is_quick(&self) -> bool {
            false
        }

        fn raw_verdict(&self, _baseline_obs: &[SeedObservation]) -> RawGateVerdict {
            RawGateVerdict::Pass
        }

        fn run_seed(&self, seed: u64, control: Option<ControlId>) -> SeedObservation {
            let jitter = ((seed as f32) - 3.0) * 0.005;
            let acc = match control {
                None => self.baseline_acc + jitter,
                Some(ControlId::ShuffledLabels) => self.shuffled_acc + jitter,
                Some(ControlId::FrozenWeights) => self.frozen_acc + jitter,
                Some(_) => self.ablated_acc + jitter,
            };
            SeedObservation {
                seed,
                primary_metric: acc.clamp(0.0, 1.0),
                secondary_metric: None,
                secondary_metric_name: None,
                activity_sparsity: Some(0.1),
                n_params: 100,
                n_eval_samples: 100,
            }
        }
    }

    #[test]
    fn synthetic_leaky_runner_triggers_invalid_harness_downgrade() {
        let leaky = SyntheticAdapter {
            baseline_acc: 0.92,
            shuffled_acc: 0.85, // Leaks labels far above 0.50 chance bound!
            frozen_acc: 0.50,
            ablated_acc: 0.55,
        };
        let eval = FalsificationEvaluator::default();
        let report = eval.evaluate_gate(
            &leaky,
            &[ControlId::ShuffledLabels, ControlId::FrozenWeights],
        );
        assert_eq!(report.raw_verdict, RawGateVerdict::Pass);
        assert_eq!(report.audit_status, AuditStatus::InvalidHarness);
        assert!(
            report
                .downgrade_reasons
                .iter()
                .any(|r| r.contains("shuffled-labels")),
            "expected shuffled-labels downgrade reason, got {:?}",
            report.downgrade_reasons
        );
    }

    #[test]
    fn synthetic_frozen_matching_trained_triggers_falsified_downgrade() {
        let flat = SyntheticAdapter {
            baseline_acc: 0.72,
            shuffled_acc: 0.50,
            frozen_acc: 0.72, // Frozen weights match trained baseline!
            ablated_acc: 0.52,
        };
        let eval = FalsificationEvaluator::default();
        let report = eval.evaluate_gate(
            &flat,
            &[ControlId::ShuffledLabels, ControlId::FrozenWeights],
        );
        assert_eq!(report.raw_verdict, RawGateVerdict::Pass);
        assert_eq!(report.audit_status, AuditStatus::Falsified);
        assert!(report
            .downgrade_reasons
            .iter()
            .any(|r| r.contains("frozen-weights")));
    }

    #[test]
    fn synthetic_healthy_runner_clears_all_controls_and_stays_pass() {
        let healthy = SyntheticAdapter {
            baseline_acc: 0.88,
            shuffled_acc: 0.50,
            frozen_acc: 0.51,
            ablated_acc: 0.60,
        };
        let eval = FalsificationEvaluator::default();
        let report = eval.evaluate_gate(&healthy, &ControlId::ALL);
        assert_eq!(report.audit_status, AuditStatus::Pass);
        assert!(report.downgrade_reasons.is_empty());
        assert!(report.controls.iter().all(|c| c.passed));
    }
}
