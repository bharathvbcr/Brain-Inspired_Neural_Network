//! Runtime parameter-count, compute-budget, and temporal-memory parity verifier.
//!
//! Rejects mismatched online/episodic arms **before** execution so no benchmark
//! can silently compare a production local learner against a differently sized
//! or higher-compute baseline, and audits observed `peak_temporal_bytes` vs
//! `step_state_bytes` after execution.

use std::fmt;

use binn_learn::TemporalMemoryOrder;

/// Declared and observed resource budget of one benchmark arm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArmBudgetSpec {
    pub arm_name: String,
    pub param_count: usize,
    pub ops_per_step: usize,
    pub step_state_bytes: usize,
    pub peak_temporal_bytes: usize,
    pub temporal_memory_order: TemporalMemoryOrder,
}

/// Allowed parity tolerances across arms in a single benchmark suite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParityTolerance {
    /// Maximum relative parameter count discrepancy `(max - min) / max`.
    pub max_param_ratio_diff: f64,
    /// Maximum relative per-step op discrepancy `(max - min) / max`.
    pub max_ops_ratio_diff: f64,
    /// Allowed byte slack above `step_state_bytes` for arms claiming `O(1)` memory.
    pub constant_memory_slack_bytes: usize,
}

impl Default for ParityTolerance {
    fn default() -> Self {
        Self {
            max_param_ratio_diff: 0.0,
            max_ops_ratio_diff: 0.05,
            constant_memory_slack_bytes: 0,
        }
    }
}

/// Concrete parity violation detected before or after execution.
#[derive(Clone, Debug, PartialEq)]
pub enum ParityViolation {
    EmptyArmSet,
    ParamCountMismatch {
        reference_arm: String,
        reference_params: usize,
        arm: String,
        params: usize,
        ratio_diff: f64,
        max_allowed: f64,
    },
    ComputeBudgetMismatch {
        reference_arm: String,
        reference_ops: usize,
        arm: String,
        ops: usize,
        ratio_diff: f64,
        max_allowed: f64,
    },
    ConstantMemoryViolation {
        arm: String,
        step_state_bytes: usize,
        peak_temporal_bytes: usize,
        slack_bytes: usize,
    },
}

impl fmt::Display for ParityViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyArmSet => write!(f, "parity verifier received an empty arm set"),
            Self::ParamCountMismatch {
                reference_arm,
                reference_params,
                arm,
                params,
                ratio_diff,
                max_allowed,
            } => write!(
                f,
                "parameter parity violation: `{arm}` has {params} params vs `{reference_arm}` \
                 ({reference_params} params); rel diff {ratio_diff:.4} > {max_allowed:.4}"
            ),
            Self::ComputeBudgetMismatch {
                reference_arm,
                reference_ops,
                arm,
                ops,
                ratio_diff,
                max_allowed,
            } => write!(
                f,
                "compute-budget parity violation: `{arm}` uses {ops} ops/step vs `{reference_arm}` \
                 ({reference_ops} ops/step); rel diff {ratio_diff:.4} > {max_allowed:.4}"
            ),
            Self::ConstantMemoryViolation {
                arm,
                step_state_bytes,
                peak_temporal_bytes,
                slack_bytes,
            } => write!(
                f,
                "O(1) temporal memory violation: `{arm}` peaked at {peak_temporal_bytes} bytes \
                 > step_state_bytes ({step_state_bytes}) + slack ({slack_bytes})"
            ),
        }
    }
}

fn rel_diff(a: usize, b: usize) -> f64 {
    let hi = a.max(b);
    if hi == 0 {
        return 0.0;
    }
    let lo = a.min(b);
    (hi - lo) as f64 / hi as f64
}

/// Verify parameter-count and compute-budget parity across all arms **before** running.
pub fn verify_pre_run_parity(
    arms: &[ArmBudgetSpec],
    tol: &ParityTolerance,
) -> Result<(), Vec<ParityViolation>> {
    if arms.is_empty() {
        return Err(vec![ParityViolation::EmptyArmSet]);
    }
    let reference = &arms[0];
    let mut violations = Vec::new();
    for arm in arms.iter().skip(1) {
        let p_diff = rel_diff(reference.param_count, arm.param_count);
        if p_diff > tol.max_param_ratio_diff {
            violations.push(ParityViolation::ParamCountMismatch {
                reference_arm: reference.arm_name.clone(),
                reference_params: reference.param_count,
                arm: arm.arm_name.clone(),
                params: arm.param_count,
                ratio_diff: p_diff,
                max_allowed: tol.max_param_ratio_diff,
            });
        }
        let o_diff = rel_diff(reference.ops_per_step, arm.ops_per_step);
        if o_diff > tol.max_ops_ratio_diff {
            violations.push(ParityViolation::ComputeBudgetMismatch {
                reference_arm: reference.arm_name.clone(),
                reference_ops: reference.ops_per_step,
                arm: arm.arm_name.clone(),
                ops: arm.ops_per_step,
                ratio_diff: o_diff,
                max_allowed: tol.max_ops_ratio_diff,
            });
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

/// Audit post-run `peak_temporal_bytes` against `step_state_bytes` for all `O(1)` arms.
pub fn verify_post_run_memory(
    arms: &[ArmBudgetSpec],
    tol: &ParityTolerance,
) -> Result<(), Vec<ParityViolation>> {
    let mut violations = Vec::new();
    for arm in arms {
        if arm.temporal_memory_order == TemporalMemoryOrder::ConstantO1 {
            let limit = arm
                .step_state_bytes
                .saturating_add(tol.constant_memory_slack_bytes);
            if arm.peak_temporal_bytes > limit {
                violations.push(ParityViolation::ConstantMemoryViolation {
                    arm: arm.arm_name.clone(),
                    step_state_bytes: arm.step_state_bytes,
                    peak_temporal_bytes: arm.peak_temporal_bytes,
                    slack_bytes: tol.constant_memory_slack_bytes,
                });
            }
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

/// Format parity violations as a readable error string for runners.
pub fn format_violations(violations: &[ParityViolation]) -> String {
    violations
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}
