//! Shared statistical gating (`StatGate`) and declarative preregistered loss gates (`LossGateSpec`).
//!
//! Pure Rust with zero third-party dependencies beyond the workspace allowlist
//! (`binn_core::Rng` for deterministic bootstrap resampling and
//! `binn_learn::input_rate_control::hierarchical_bootstrap` for per-example
//! paired predictions).
//!
//! Every non-C1 benchmark runner and targeted standalone experiment routes its
//! pass/fail decision through [`StatGate`] so that:
//! - Small-sample confidence bounds use exact two-sided 95% Student-t critical
//!   values (`t_crit_95(df)`) and/or deterministic paired bootstrap intervals
//!   rather than asymptotic `Z_95 = 1.96` or bare `1e-6` point-mean margins.
//! - Every runner encodes an executable [`LossGateSpec`] inside its Rust
//!   configuration and hashes that specification into its config hash.
//! - Underpowered or quick schedules fail closed to [`StatGateVerdict::Pilot`],
//!   and non-finite or malformed inputs fail closed to
//!   [`StatGateVerdict::InvalidHarness`].

use binn_core::Rng;
use binn_learn::input_rate_control::{
    hierarchical_bootstrap, EquivalenceSummary, PairedPredictions,
};

/// Default deterministic bootstrap draw count for paired confidence intervals.
pub const DEFAULT_BOOTSTRAP_DRAWS: usize = 2_000;

/// Domain-separation salt for paired bootstrap resampling.
const BOOTSTRAP_SALT: u64 = 0x57A7_6A7E_B007_57A9;

/// Domain-separation salt for slope bootstrap resampling.
const SLOPE_BOOTSTRAP_SALT: u64 = 0x57A7_6A7E_5109_E001;

/// Exact two-sided 95% Student-t critical values (`t_{0.975, df}`) for `df = 1..=30`.
const T_CRIT_95_TABLE: [f64; 30] = [
    12.706_204_736_432_095,  // df = 1
    4.302_652_729_911_275,   // df = 2
    3.182_446_305_284_263,   // df = 3
    2.776_445_105_197_798_7, // df = 4
    2.570_581_836_614_739_5, // df = 5
    2.446_911_848_791_680_6, // df = 6
    2.364_624_251_010_299_3, // df = 7
    2.306_004_135_033_370_4, // df = 8
    2.262_157_162_740_991_5, // df = 9
    2.228_138_851_964_938_5, // df = 10
    2.200_985_160_082_949,   // df = 11
    2.178_812_829_663_417_7, // df = 12
    2.160_368_656_461_012_7, // df = 13
    2.144_786_687_916_927_3, // df = 14
    2.131_449_545_559_323,   // df = 15
    2.119_905_299_221_011_2, // df = 16
    2.109_815_577_833_180_6, // df = 17
    2.100_922_040_240_96,    // df = 18
    2.093_024_054_408_263,   // df = 19
    2.085_963_447_265_836_4, // df = 20
    2.079_613_844_727_662,   // df = 21
    2.073_873_067_904_014_7, // df = 22
    2.068_657_610_419_040_6, // df = 23
    2.063_898_561_628_020_5, // df = 24
    2.059_538_552_753_294,   // df = 25
    2.055_529_438_642_871,   // df = 26
    2.051_830_516_480_283_3, // df = 27
    2.048_407_141_795_244,   // df = 28
    2.045_229_642_132_703,   // df = 29
    2.042_272_456_301_237_3, // df = 30
];

/// Exact two-sided 95% Student-t critical value `t_{0.975, df}`.
///
/// - For `df == 0`, returns `f32::INFINITY` (fail-closed: a single observation
///   cannot establish finite sampling uncertainty).
/// - For `df in 1..=30`, returns the exact tabulated critical value.
/// - For `df > 30`, uses the 4-term Cornish-Fisher asymptotic expansion around
///   `z_{0.975} = 1.959963984540054`, which matches the exact quantile to
///   better than `1e-6` for all `df >= 31`.
pub fn t_crit_95(df: usize) -> f32 {
    if df == 0 {
        return f32::INFINITY;
    }
    if df <= T_CRIT_95_TABLE.len() {
        return T_CRIT_95_TABLE[df - 1] as f32;
    }
    let z = 1.959_963_984_540_054f64;
    let z2 = z * z;
    let z3 = z2 * z;
    let z5 = z3 * z2;
    let z7 = z5 * z2;
    let z9 = z7 * z2;
    let v = df as f64;
    let v2 = v * v;
    let v3 = v2 * v;
    let v4 = v2 * v2;
    let g1 = (z3 + z) / 4.0;
    let g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0;
    let g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / 384.0;
    let g4 = (79.0 * z9 + 776.0 * z7 + 1482.0 * z5 - 1920.0 * z3 - 945.0 * z) / 92_160.0;
    (z + g1 / v + g2 / v2 + g3 / v3 + g4 / v4) as f32
}

/// Summary of a 95% confidence interval for a scalar or paired-delta estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfidenceInterval {
    pub point: f32,
    pub lower_95: f32,
    pub upper_95: f32,
    pub se: f32,
    pub n: usize,
}

impl ConfidenceInterval {
    /// True if point, lower, upper, and se are all finite.
    pub fn is_finite(&self) -> bool {
        self.point.is_finite()
            && self.lower_95.is_finite()
            && self.upper_95.is_finite()
            && self.se.is_finite()
    }

    /// Format as `point [lower, upper]` with 4 decimal places.
    pub fn format_short(&self) -> String {
        format!(
            "{:.4} [{:.4}, {:.4}]",
            self.point, self.lower_95, self.upper_95
        )
    }

    /// Format just the interval `[lower, upper]` with 4 decimal places.
    pub fn format_bounds(&self) -> String {
        format!("[{:.4}, {:.4}]", self.lower_95, self.upper_95)
    }
}

/// Two-sided 95% Student-t confidence interval for a slice of per-seed values.
///
/// - Empty slice -> all fields `NaN`, `n = 0`.
/// - Single element -> `point = values[0]`, `lower_95 = upper_95 = point`,
///   `se = 0.0`, `n = 1` (single-seed point estimate; `StatGate` still marks
///   `n < scientific_n_seeds` as `PILOT`).
/// - Two or more elements -> `point ± t_crit_95(n - 1) * se`.
pub fn student_t_ci_95(values: &[f32]) -> ConfidenceInterval {
    let n = values.len();
    if n == 0 {
        return ConfidenceInterval {
            point: f32::NAN,
            lower_95: f32::NAN,
            upper_95: f32::NAN,
            se: f32::NAN,
            n: 0,
        };
    }
    if values.iter().any(|v| !v.is_finite()) {
        return ConfidenceInterval {
            point: f32::NAN,
            lower_95: f32::NAN,
            upper_95: f32::NAN,
            se: f32::NAN,
            n,
        };
    }
    let point = values.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    if n == 1 {
        let p = point as f32;
        return ConfidenceInterval {
            point: p,
            lower_95: p,
            upper_95: p,
            se: 0.0,
            n: 1,
        };
    }
    let var = values
        .iter()
        .map(|&v| {
            let d = v as f64 - point;
            d * d
        })
        .sum::<f64>()
        / (n - 1) as f64;
    let se = (var / n as f64).sqrt();
    let half = t_crit_95(n - 1) as f64 * se;
    ConfidenceInterval {
        point: point as f32,
        lower_95: (point - half) as f32,
        upper_95: (point + half) as f32,
        se: se as f32,
        n,
    }
}

/// Lower 95% Student-t bound for a slice of per-seed values.
///
/// Empty returns `NaN`; single element returns that element; `n >= 2` returns
/// `mean - t_crit_95(n - 1) * se`.
pub fn student_t_lcb_95(values: &[f32]) -> f32 {
    student_t_ci_95(values).lower_95
}

/// Paired two-sided 95% Student-t confidence interval on `treatment[i] - baseline[i]`.
pub fn paired_student_t_ci_95(
    treatment: &[f32],
    baseline: &[f32],
) -> Result<ConfidenceInterval, String> {
    let deltas = paired_deltas(treatment, baseline)?;
    Ok(student_t_ci_95(&deltas))
}

/// Deterministic paired bootstrap 95% percentile confidence interval on
/// `treatment[i] - baseline[i]`, backed by [`binn_core::Rng`].
pub fn paired_bootstrap_ci(
    treatment: &[f32],
    baseline: &[f32],
    master_seed: u64,
    draws: usize,
) -> Result<ConfidenceInterval, String> {
    let deltas = paired_deltas(treatment, baseline)?;
    bootstrap_mean_ci(&deltas, master_seed, draws)
}

/// Deterministic bootstrap 95% percentile confidence interval on the mean of `values`,
/// backed by [`binn_core::Rng`].
pub fn bootstrap_mean_ci(
    values: &[f32],
    master_seed: u64,
    draws: usize,
) -> Result<ConfidenceInterval, String> {
    if values.is_empty() {
        return Err("bootstrap_mean_ci requires at least one observation".into());
    }
    if draws < 100 {
        return Err(format!(
            "bootstrap_mean_ci requires at least 100 draws (got {draws})"
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err("bootstrap_mean_ci received non-finite input".into());
    }
    let n = values.len();
    let point = (values.iter().map(|&v| v as f64).sum::<f64>() / n as f64) as f32;
    let se = student_t_ci_95(values).se;

    // Zero-variance fast path preserves exact point without floating-point drift.
    let first = values[0];
    if values.iter().all(|&v| v == first) {
        return Ok(ConfidenceInterval {
            point: first,
            lower_95: first,
            upper_95: first,
            se: 0.0,
            n,
        });
    }

    let mut rng = Rng::new(master_seed ^ BOOTSTRAP_SALT);
    let mut samples = Vec::with_capacity(draws);
    for _ in 0..draws {
        let mut sum = 0.0f64;
        for _ in 0..n {
            sum += values[rng.gen_index(n)] as f64;
        }
        samples.push((sum / n as f64) as f32);
    }
    samples.sort_by(f32::total_cmp);
    let lower_95 = percentile(&samples, 0.025);
    let upper_95 = percentile(&samples, 0.975);
    Ok(ConfidenceInterval {
        point,
        lower_95,
        upper_95,
        se,
        n,
    })
}

/// Deterministic bootstrap 95% confidence interval on the ordinary least-squares
/// slope of `y ~ slope * x + intercept` across matched seeds.
///
/// `per_point_seeds[p]` holds the per-seed outcomes for x-coordinate `x_values[p]`.
/// All points must have the same number of seeds `n_seeds >= 1`, and resampling
/// draws matched seed indices with replacement so seed correlations across the
/// sweep are preserved.
pub fn bootstrap_slope_ci(
    x_values: &[f32],
    per_point_seeds: &[Vec<f32>],
    master_seed: u64,
    draws: usize,
) -> Result<ConfidenceInterval, String> {
    if x_values.len() < 2 || x_values.len() != per_point_seeds.len() {
        return Err("bootstrap_slope_ci requires at least 2 matching x/y points".into());
    }
    if draws < 100 {
        return Err(format!(
            "bootstrap_slope_ci requires at least 100 draws (got {draws})"
        ));
    }
    let n_seeds = per_point_seeds[0].len();
    if n_seeds == 0 || per_point_seeds.iter().any(|s| s.len() != n_seeds) {
        return Err("bootstrap_slope_ci requires non-empty equal-length seed slices".into());
    }
    if x_values.iter().any(|v| !v.is_finite())
        || per_point_seeds
            .iter()
            .any(|s| s.iter().any(|v| !v.is_finite()))
    {
        return Err("bootstrap_slope_ci received non-finite input".into());
    }

    let point_means: Vec<f32> = per_point_seeds
        .iter()
        .map(|s| (s.iter().map(|&v| v as f64).sum::<f64>() / n_seeds as f64) as f32)
        .collect();
    let point = ols_slope(x_values, &point_means);

    if n_seeds == 1 {
        return Ok(ConfidenceInterval {
            point,
            lower_95: point,
            upper_95: point,
            se: 0.0,
            n: 1,
        });
    }

    let mut rng = Rng::new(master_seed ^ SLOPE_BOOTSTRAP_SALT);
    let mut slopes = Vec::with_capacity(draws);
    let mut drawn_indices = vec![0usize; n_seeds];
    let mut ys = vec![0.0f32; x_values.len()];
    for _ in 0..draws {
        for idx in &mut drawn_indices {
            *idx = rng.gen_index(n_seeds);
        }
        for (p, seeds) in per_point_seeds.iter().enumerate() {
            let sum: f64 = drawn_indices.iter().map(|&i| seeds[i] as f64).sum();
            ys[p] = (sum / n_seeds as f64) as f32;
        }
        slopes.push(ols_slope(x_values, &ys));
    }
    slopes.sort_by(f32::total_cmp);
    let lower_95 = percentile(&slopes, 0.025);
    let upper_95 = percentile(&slopes, 0.975);
    let mean_boot = slopes.iter().map(|&v| v as f64).sum::<f64>() / draws as f64;
    let boot_var = slopes
        .iter()
        .map(|&v| {
            let d = v as f64 - mean_boot;
            d * d
        })
        .sum::<f64>()
        / (draws - 1) as f64;
    Ok(ConfidenceInterval {
        point,
        lower_95,
        upper_95,
        se: boot_var.sqrt() as f32,
        n: n_seeds,
    })
}

/// Shared wrapper around [`binn_learn::input_rate_control::hierarchical_bootstrap`]
/// returning both a [`ConfidenceInterval`] and the underlying [`EquivalenceSummary`].
///
/// Resamples seeds and then examples within each sampled seed, so per-example
/// paired predictions and per-seed metric vectors both produce 95% confidence
/// intervals through `stat_gate`.
pub fn hierarchical_paired_ci(
    pairs: &[PairedPredictions],
    master_seed: u64,
    draws: usize,
) -> Result<(ConfidenceInterval, EquivalenceSummary), String> {
    let summary = hierarchical_bootstrap(pairs, master_seed, draws)?;
    let seed_deltas: Vec<f32> = pairs
        .iter()
        .map(PairedPredictions::hidden_minus_input)
        .collect();
    let se = student_t_ci_95(&seed_deltas).se;
    let ci = ConfidenceInterval {
        point: summary.mean_hidden_minus_input,
        lower_95: summary.lower_95,
        upper_95: summary.upper_95,
        se,
        n: pairs.len(),
    };
    Ok((ci, summary))
}

/// Direction of a preregistered statistical comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComparisonDirection {
    /// Paired `treatment - baseline` must have `lower_95 > min_margin`.
    HigherIsBetter,
    /// Paired `baseline - treatment` must have `lower_95 > min_margin`
    /// (i.e. treatment is lower than baseline by at least `min_margin`).
    LowerIsBetter,
    /// One-sample or slope estimate must have `lower_95 >= min_margin`.
    AtLeastFloor,
}

impl ComparisonDirection {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HigherIsBetter => "higher-is-better",
            Self::LowerIsBetter => "lower-is-better",
            Self::AtLeastFloor => "at-least-floor",
        }
    }

    const fn tag(self) -> u64 {
        match self {
            Self::HigherIsBetter => 1,
            Self::LowerIsBetter => 2,
            Self::AtLeastFloor => 3,
        }
    }
}

/// Confidence bound construction method for [`LossGateSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfidenceMethod {
    /// Exact two-sided 95% Student-t interval (`t_crit_95(n - 1)`).
    StudentT,
    /// Deterministic paired bootstrap percentile 95% interval.
    PairedBootstrap { draws: usize },
    /// Conservative intersection: `lower = min(t_lo, boot_lo)`, `upper = max(t_hi, boot_hi)`.
    ConservativeMin { draws: usize },
}

impl ConfidenceMethod {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StudentT => "student-t-95",
            Self::PairedBootstrap { .. } => "paired-bootstrap-95",
            Self::ConservativeMin { .. } => "conservative-min(student-t,bootstrap)-95",
        }
    }

    fn mix_into_hash(self, h: &mut u64) {
        match self {
            Self::StudentT => {
                fnv_mix(h, 1);
                fnv_mix(h, 0);
            }
            Self::PairedBootstrap { draws } => {
                fnv_mix(h, 2);
                fnv_mix(h, draws as u64);
            }
            Self::ConservativeMin { draws } => {
                fnv_mix(h, 3);
                fnv_mix(h, draws as u64);
            }
        }
    }
}

/// Explicit BINN-loss condition encoded inside a [`LossGateSpec`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BinnLossCondition {
    /// BINN loses if its 95% lower bound fails to clear the paired margin.
    BoundFailsMargin,
    /// BINN loses if its 95% lower bound falls below an absolute accuracy floor.
    AccuracyLowerBoundBelowFloor(f32),
    /// BINN loses if local forgetting is not lower than the replay baseline
    /// with 95% confidence.
    ForgettingNotBelowBaseline,
    /// BINN loses if the log-linear scaling slope 95% lower bound is non-positive.
    SlopeNonPositive,
    /// BINN loses if modeled work-per-accuracy is not below the matched baseline
    /// at matched accuracy.
    WorkNotBelowBaseline,
}

impl BinnLossCondition {
    pub fn describe(self) -> String {
        match self {
            Self::BoundFailsMargin => {
                "95% CI lower bound fails to clear preregistered margin".into()
            }
            Self::AccuracyLowerBoundBelowFloor(floor) => {
                format!("95% CI lower bound below accuracy floor {floor:.3}")
            }
            Self::ForgettingNotBelowBaseline => {
                "local forgetting not strictly below replay baseline at 95% CI".into()
            }
            Self::SlopeNonPositive => "log-linear scaling slope 95% lower bound <= 0".into(),
            Self::WorkNotBelowBaseline => {
                "local work/accuracy not below baseline or accuracy not matched at 95% CI".into()
            }
        }
    }

    fn mix_into_hash(self, h: &mut u64) {
        match self {
            Self::BoundFailsMargin => {
                fnv_mix(h, 1);
                fnv_mix(h, 0);
            }
            Self::AccuracyLowerBoundBelowFloor(floor) => {
                fnv_mix(h, 2);
                fnv_mix(h, u64::from(floor.to_bits()));
            }
            Self::ForgettingNotBelowBaseline => {
                fnv_mix(h, 3);
                fnv_mix(h, 0);
            }
            Self::SlopeNonPositive => {
                fnv_mix(h, 4);
                fnv_mix(h, 0);
            }
            Self::WorkNotBelowBaseline => {
                fnv_mix(h, 5);
                fnv_mix(h, 0);
            }
        }
    }
}

/// Declarative, hashable preregistered loss gate specification.
#[derive(Clone, Debug, PartialEq)]
pub struct LossGateSpec {
    pub name: &'static str,
    pub scientific_n_seeds: usize,
    pub direction: ComparisonDirection,
    pub min_margin: f32,
    pub confidence: ConfidenceMethod,
    pub loss_condition: BinnLossCondition,
}

impl LossGateSpec {
    /// Mix every field of this specification into an FNV-1a 64-bit config hash.
    pub fn mix_into_hash(&self, h: &mut u64) {
        for &b in self.name.as_bytes() {
            fnv_mix(h, u64::from(b));
        }
        fnv_mix(h, self.scientific_n_seeds as u64);
        fnv_mix(h, self.direction.tag());
        fnv_mix(h, u64::from(self.min_margin.to_bits()));
        self.confidence.mix_into_hash(h);
        self.loss_condition.mix_into_hash(h);
    }

    /// Concise single-line markdown description of the preregistered gate.
    pub fn summary_line(&self) -> String {
        format!(
            "`{}` (n_sci>={}, dir={}, margin={:.4}, ci={}, loss_if: {})",
            self.name,
            self.scientific_n_seeds,
            self.direction.as_str(),
            self.min_margin,
            self.confidence.as_str(),
            self.loss_condition.describe()
        )
    }
}

/// Disclosure of whether dataset generation and deletion/corruption masks vary
/// independently per seed or are shared across training seeds (see
/// `docs/STUDY_NOTES.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedIndependence {
    /// Each seed draws its own dataset split / masks and training initialization.
    IndependentPerSeed,
    /// Training seeds share a frozen dataset split or deletion-mask set.
    SharedDatasetOrMasks { detail: &'static str },
}

impl SeedIndependence {
    pub fn header_line(self) -> String {
        match self {
            Self::IndependentPerSeed => {
                "- seed independence: independent dataset/mask and training seeds per replicate"
                    .into()
            }
            Self::SharedDatasetOrMasks { detail } => {
                format!("- seed independence: SHARED dataset/mask seed across training seeds ({detail})")
            }
        }
    }
}

/// Fail-closed verdict returned by [`StatGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatGateVerdict {
    Pass,
    Fail,
    Pilot,
    InvalidHarness,
}

impl StatGateVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Pilot => "PILOT",
            Self::InvalidHarness => "INVALID_HARNESS",
        }
    }
}

/// Full outcome of evaluating a [`LossGateSpec`] through [`StatGate`].
#[derive(Clone, Debug, PartialEq)]
pub struct StatGateOutcome {
    pub gate_name: &'static str,
    pub verdict: StatGateVerdict,
    /// Effective 95% confidence interval used for the decision (positive favors treatment).
    pub ci: ConfidenceInterval,
    /// Student-t 95% confidence interval (when applicable).
    pub student_t_ci: ConfidenceInterval,
    /// Bootstrap 95% confidence interval (when applicable).
    pub bootstrap_ci: Option<ConfidenceInterval>,
    /// True if the preregistered BINN-loss condition fired.
    pub binn_loss_triggered: bool,
    /// Human-readable rationale for markdown reports.
    pub rationale: String,
}

impl StatGateOutcome {
    /// One-line markdown summary of the gate result.
    pub fn summary_line(&self) -> String {
        format!(
            "`{}`: **{}** — delta/est {} (n={}, binn_loss={}; {})",
            self.gate_name,
            self.verdict.as_str(),
            self.ci.format_short(),
            self.ci.n,
            self.binn_loss_triggered,
            self.rationale
        )
    }
}

/// Stateless evaluator for preregistered statistical gates.
pub struct StatGate;

impl StatGate {
    /// Evaluate paired per-seed vectors `(treatment, baseline)` against `spec`.
    ///
    /// For `HigherIsBetter`, oriented delta is `treatment[i] - baseline[i]`.
    /// For `LowerIsBetter`, oriented delta is `baseline[i] - treatment[i]`
    /// (so positive delta means treatment is lower than baseline).
    /// For `AtLeastFloor`, evaluates `treatment` directly against `min_margin`.
    pub fn evaluate_paired(
        spec: &LossGateSpec,
        treatment: &[f32],
        baseline: &[f32],
        master_seed: u64,
        quick: bool,
        harness_valid: bool,
    ) -> StatGateOutcome {
        if spec.direction == ComparisonDirection::AtLeastFloor {
            return Self::evaluate_sample(spec, treatment, master_seed, quick, harness_valid);
        }
        let oriented = match spec.direction {
            ComparisonDirection::HigherIsBetter => paired_deltas(treatment, baseline),
            ComparisonDirection::LowerIsBetter => paired_deltas(baseline, treatment),
            ComparisonDirection::AtLeastFloor => unreachable!(),
        };
        let deltas = match oriented {
            Ok(d) => d,
            Err(err) => {
                return invalid_outcome(spec.name, err);
            }
        };
        Self::evaluate_oriented(spec, &deltas, master_seed, quick, harness_valid)
    }

    /// Evaluate a single per-seed metric slice against `spec` (e.g., accuracy floor).
    pub fn evaluate_sample(
        spec: &LossGateSpec,
        values: &[f32],
        master_seed: u64,
        quick: bool,
        harness_valid: bool,
    ) -> StatGateOutcome {
        if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
            return invalid_outcome(
                spec.name,
                "empty or non-finite per-seed sample slice".into(),
            );
        }
        Self::evaluate_oriented(spec, values, master_seed, quick, harness_valid)
    }

    /// Evaluate a precomputed confidence interval (such as a bootstrap slope CI)
    /// against `spec`.
    pub fn evaluate_interval(
        spec: &LossGateSpec,
        ci: ConfidenceInterval,
        quick: bool,
        harness_valid: bool,
    ) -> StatGateOutcome {
        if !harness_valid || !ci.is_finite() || ci.n == 0 {
            return StatGateOutcome {
                gate_name: spec.name,
                verdict: StatGateVerdict::InvalidHarness,
                ci,
                student_t_ci: ci,
                bootstrap_ci: Some(ci),
                binn_loss_triggered: false,
                rationale: if !harness_valid {
                    "harness validity check failed".into()
                } else {
                    "non-finite or empty interval".into()
                },
            };
        }
        if quick || ci.n < spec.scientific_n_seeds || ci.n < 2 {
            return StatGateOutcome {
                gate_name: spec.name,
                verdict: StatGateVerdict::Pilot,
                ci,
                student_t_ci: ci,
                bootstrap_ci: Some(ci),
                binn_loss_triggered: false,
                rationale: format!(
                    "underpowered/pilot schedule (n={} < scientific_n_seeds={})",
                    ci.n, spec.scientific_n_seeds
                ),
            };
        }
        let clears = match spec.direction {
            ComparisonDirection::AtLeastFloor => ci.lower_95 >= spec.min_margin,
            ComparisonDirection::HigherIsBetter | ComparisonDirection::LowerIsBetter => {
                ci.lower_95 > spec.min_margin
            }
        };
        if clears {
            StatGateOutcome {
                gate_name: spec.name,
                verdict: StatGateVerdict::Pass,
                ci,
                student_t_ci: ci,
                bootstrap_ci: Some(ci),
                binn_loss_triggered: false,
                rationale: format!(
                    "95% lower bound {:.4} cleared margin {:.4}",
                    ci.lower_95, spec.min_margin
                ),
            }
        } else {
            StatGateOutcome {
                gate_name: spec.name,
                verdict: StatGateVerdict::Fail,
                ci,
                student_t_ci: ci,
                bootstrap_ci: Some(ci),
                binn_loss_triggered: true,
                rationale: spec.loss_condition.describe(),
            }
        }
    }

    fn evaluate_oriented(
        spec: &LossGateSpec,
        oriented: &[f32],
        master_seed: u64,
        quick: bool,
        harness_valid: bool,
    ) -> StatGateOutcome {
        let t_ci = student_t_ci_95(oriented);
        let boot_ci = match spec.confidence {
            ConfidenceMethod::StudentT => None,
            ConfidenceMethod::PairedBootstrap { draws }
            | ConfidenceMethod::ConservativeMin { draws } => {
                match bootstrap_mean_ci(oriented, master_seed, draws) {
                    Ok(ci) => Some(ci),
                    Err(err) => return invalid_outcome(spec.name, err),
                }
            }
        };
        let effective_ci = match (spec.confidence, boot_ci) {
            (ConfidenceMethod::StudentT, _) => t_ci,
            (ConfidenceMethod::PairedBootstrap { .. }, Some(b)) => b,
            (ConfidenceMethod::ConservativeMin { .. }, Some(b)) => ConfidenceInterval {
                point: t_ci.point,
                lower_95: t_ci.lower_95.min(b.lower_95),
                upper_95: t_ci.upper_95.max(b.upper_95),
                se: t_ci.se,
                n: t_ci.n,
            },
            (_, None) => t_ci,
        };

        if !harness_valid || !effective_ci.is_finite() {
            return StatGateOutcome {
                gate_name: spec.name,
                verdict: StatGateVerdict::InvalidHarness,
                ci: effective_ci,
                student_t_ci: t_ci,
                bootstrap_ci: boot_ci,
                binn_loss_triggered: false,
                rationale: if !harness_valid {
                    "harness validity check failed".into()
                } else {
                    "non-finite confidence interval".into()
                },
            };
        }

        if quick || effective_ci.n < spec.scientific_n_seeds || effective_ci.n < 2 {
            return StatGateOutcome {
                gate_name: spec.name,
                verdict: StatGateVerdict::Pilot,
                ci: effective_ci,
                student_t_ci: t_ci,
                bootstrap_ci: boot_ci,
                binn_loss_triggered: false,
                rationale: format!(
                    "pilot/underpowered schedule (n={} < scientific_n_seeds={})",
                    effective_ci.n, spec.scientific_n_seeds
                ),
            };
        }

        let clears = match spec.direction {
            ComparisonDirection::AtLeastFloor => effective_ci.lower_95 >= spec.min_margin,
            ComparisonDirection::HigherIsBetter | ComparisonDirection::LowerIsBetter => {
                effective_ci.lower_95 > spec.min_margin
            }
        };

        let floor_ok = match spec.loss_condition {
            BinnLossCondition::AccuracyLowerBoundBelowFloor(floor) => {
                effective_ci.lower_95 >= floor
            }
            _ => true,
        };

        if clears && floor_ok {
            StatGateOutcome {
                gate_name: spec.name,
                verdict: StatGateVerdict::Pass,
                ci: effective_ci,
                student_t_ci: t_ci,
                bootstrap_ci: boot_ci,
                binn_loss_triggered: false,
                rationale: format!(
                    "95% lower bound {:.4} cleared margin {:.4}",
                    effective_ci.lower_95, spec.min_margin
                ),
            }
        } else {
            StatGateOutcome {
                gate_name: spec.name,
                verdict: StatGateVerdict::Fail,
                ci: effective_ci,
                student_t_ci: t_ci,
                bootstrap_ci: boot_ci,
                binn_loss_triggered: true,
                rationale: spec.loss_condition.describe(),
            }
        }
    }
}

fn paired_deltas(a: &[f32], b: &[f32]) -> Result<Vec<f32>, String> {
    if a.is_empty() || a.len() != b.len() {
        return Err(format!(
            "paired comparison requires non-empty equal-length slices (got {} vs {})",
            a.len(),
            b.len()
        ));
    }
    let mut deltas = Vec::with_capacity(a.len());
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err("paired comparison received non-finite value".into());
        }
        deltas.push(x - y);
    }
    Ok(deltas)
}

fn invalid_outcome(gate_name: &'static str, rationale: String) -> StatGateOutcome {
    let nan_ci = ConfidenceInterval {
        point: f32::NAN,
        lower_95: f32::NAN,
        upper_95: f32::NAN,
        se: f32::NAN,
        n: 0,
    };
    StatGateOutcome {
        gate_name,
        verdict: StatGateVerdict::InvalidHarness,
        ci: nan_ci,
        student_t_ci: nan_ci,
        bootstrap_ci: None,
        binn_loss_triggered: false,
        rationale,
    }
}

fn ols_slope(xs: &[f32], ys: &[f32]) -> f32 {
    let n = xs.len() as f64;
    let mean_x = xs.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mean_y = ys.iter().map(|&y| y as f64).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x as f64 - mean_x;
        num += dx * (y as f64 - mean_y);
        den += dx * dx;
    }
    if den.abs() < 1e-12 {
        0.0
    } else {
        (num / den) as f32
    }
}

fn percentile(sorted: &[f32], q: f32) -> f32 {
    let idx = ((sorted.len() - 1) as f32 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn fnv_mix(h: &mut u64, word: u64) {
    *h ^= word;
    *h = (*h).wrapping_mul(0x100_0000_01b3);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t_crit_95_matches_exact_table_and_asymptotic_limit() {
        assert!(t_crit_95(0).is_infinite());
        assert!((t_crit_95(1) - 12.706_205).abs() < 1e-5);
        assert!((t_crit_95(2) - 4.302_653).abs() < 1e-5);
        assert!((t_crit_95(5) - 2.570_582).abs() < 1e-5);
        assert!((t_crit_95(9) - 2.262_157).abs() < 1e-5);
        assert!((t_crit_95(19) - 2.093_024).abs() < 1e-5);
        assert!((t_crit_95(30) - 2.042_272).abs() < 1e-5);
        // Cornish-Fisher continuity at df=31 and large-df convergence to 1.96
        assert!(t_crit_95(31) < t_crit_95(30));
        assert!((t_crit_95(120) - 1.979_93).abs() < 1e-4);
        assert!((t_crit_95(10_000) - 1.959_964).abs() < 5e-4);
        // Monotonic decrease with df
        for df in 1..60 {
            assert!(t_crit_95(df) > t_crit_95(df + 1));
        }
    }

    #[test]
    fn paired_bootstrap_ci_is_deterministic_and_zero_variance_safe() {
        let a = [0.80, 0.82, 0.79, 0.81, 0.83, 0.80, 0.84, 0.78, 0.81, 0.82];
        let b = [0.70, 0.71, 0.72, 0.69, 0.70, 0.71, 0.72, 0.70, 0.71, 0.70];
        let ci1 = paired_bootstrap_ci(&a, &b, 0x1234, 1_000).unwrap();
        let ci2 = paired_bootstrap_ci(&a, &b, 0x1234, 1_000).unwrap();
        assert_eq!(
            ci1, ci2,
            "same seed must produce bit-identical bootstrap CI"
        );
        assert!(ci1.lower_95 > 0.05 && ci1.upper_95 < 0.15);

        // Zero-variance edge case
        let z_a = [0.75; 8];
        let z_b = [0.50; 8];
        let z_ci = paired_bootstrap_ci(&z_a, &z_b, 0x9999, 500).unwrap();
        assert_eq!(z_ci.point, 0.25);
        assert_eq!(z_ci.lower_95, 0.25);
        assert_eq!(z_ci.upper_95, 0.25);
        assert_eq!(z_ci.se, 0.0);
    }

    #[test]
    fn noisy_zero_effect_pairs_fail_stat_gate() {
        // Point mean slightly positive (+0.005), but variance swamps it.
        let treatment = [0.60, 0.45, 0.70, 0.40, 0.65, 0.48, 0.62, 0.42, 0.58, 0.55];
        let baseline = [0.50, 0.55, 0.52, 0.58, 0.50, 0.55, 0.54, 0.56, 0.55, 0.55];
        let spec = LossGateSpec {
            name: "noisy-zero-effect",
            scientific_n_seeds: 10,
            direction: ComparisonDirection::HigherIsBetter,
            min_margin: 0.0,
            confidence: ConfidenceMethod::ConservativeMin { draws: 1_000 },
            loss_condition: BinnLossCondition::BoundFailsMargin,
        };
        let outcome = StatGate::evaluate_paired(&spec, &treatment, &baseline, 42, false, true);
        assert!(outcome.ci.point > 0.0, "point mean is positive");
        assert!(outcome.ci.lower_95 < 0.0, "95% CI must cross zero");
        assert_eq!(outcome.verdict, StatGateVerdict::Fail);
        assert!(outcome.binn_loss_triggered);
    }

    #[test]
    fn underpowered_and_invalid_inputs_fail_closed() {
        let spec = LossGateSpec {
            name: "power-check",
            scientific_n_seeds: 10,
            direction: ComparisonDirection::HigherIsBetter,
            min_margin: 0.02,
            confidence: ConfidenceMethod::ConservativeMin { draws: 500 },
            loss_condition: BinnLossCondition::BoundFailsMargin,
        };
        // Only 3 seeds -> PILOT even when effect is huge
        let pilot = StatGate::evaluate_paired(
            &spec,
            &[0.95, 0.96, 0.94],
            &[0.50, 0.50, 0.50],
            7,
            false,
            true,
        );
        assert_eq!(pilot.verdict, StatGateVerdict::Pilot);
        assert!(!pilot.binn_loss_triggered);

        // Non-finite input -> INVALID_HARNESS
        let nan = StatGate::evaluate_paired(
            &spec,
            &[0.9, f32::NAN, 0.9],
            &[0.5, 0.5, 0.5],
            7,
            false,
            true,
        );
        assert_eq!(nan.verdict, StatGateVerdict::InvalidHarness);

        // harness_valid == false -> INVALID_HARNESS
        let invalid = StatGate::evaluate_paired(&spec, &[0.9; 10], &[0.5; 10], 7, false, false);
        assert_eq!(invalid.verdict, StatGateVerdict::InvalidHarness);
    }

    #[test]
    fn lower_is_better_forgetting_gate_works() {
        let spec = LossGateSpec {
            name: "c2-forgetting",
            scientific_n_seeds: 8,
            direction: ComparisonDirection::LowerIsBetter,
            min_margin: 0.0,
            confidence: ConfidenceMethod::ConservativeMin { draws: 1_000 },
            loss_condition: BinnLossCondition::ForgettingNotBelowBaseline,
        };
        let local_good = [0.10, 0.12, 0.11, 0.09, 0.13, 0.10, 0.11, 0.12];
        let baseline = [0.30, 0.32, 0.29, 0.31, 0.28, 0.30, 0.31, 0.30];
        let pass = StatGate::evaluate_paired(&spec, &local_good, &baseline, 99, false, true);
        assert_eq!(pass.verdict, StatGateVerdict::Pass);
        assert!(!pass.binn_loss_triggered);

        let local_bad = [0.85, 0.90, 0.88, 0.87, 0.91, 0.89, 0.86, 0.88];
        let fail = StatGate::evaluate_paired(&spec, &local_bad, &baseline, 99, false, true);
        assert_eq!(fail.verdict, StatGateVerdict::Fail);
        assert!(fail.binn_loss_triggered);
    }

    #[test]
    fn loss_gate_spec_hash_is_sensitive_to_every_field() {
        let base = LossGateSpec {
            name: "gate-a",
            scientific_n_seeds: 10,
            direction: ComparisonDirection::HigherIsBetter,
            min_margin: 0.05,
            confidence: ConfidenceMethod::ConservativeMin { draws: 2_000 },
            loss_condition: BinnLossCondition::BoundFailsMargin,
        };
        let hash_of = |s: &LossGateSpec| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            s.mix_into_hash(&mut h);
            h
        };
        let h0 = hash_of(&base);

        let mut s1 = base.clone();
        s1.scientific_n_seeds = 12;
        assert_ne!(h0, hash_of(&s1));

        let mut s2 = base.clone();
        s2.direction = ComparisonDirection::LowerIsBetter;
        assert_ne!(h0, hash_of(&s2));

        let mut s3 = base.clone();
        s3.min_margin = 0.06;
        assert_ne!(h0, hash_of(&s3));

        let mut s4 = base.clone();
        s4.confidence = ConfidenceMethod::StudentT;
        assert_ne!(h0, hash_of(&s4));

        let mut s5 = base.clone();
        s5.loss_condition = BinnLossCondition::AccuracyLowerBoundBelowFloor(0.65);
        assert_ne!(h0, hash_of(&s5));
    }

    #[test]
    fn bootstrap_slope_ci_detects_positive_and_negative_slopes() {
        let xs = [3.0f32.ln(), 6.0f32.ln(), 12.0f32.ln(), 24.0f32.ln()];
        let rising = vec![
            vec![0.60, 0.61, 0.59, 0.60, 0.62, 0.58, 0.60, 0.61],
            vec![0.70, 0.71, 0.69, 0.70, 0.72, 0.68, 0.70, 0.71],
            vec![0.80, 0.81, 0.79, 0.80, 0.82, 0.78, 0.80, 0.81],
            vec![0.90, 0.91, 0.89, 0.90, 0.92, 0.88, 0.90, 0.91],
        ];
        let ci_pos = bootstrap_slope_ci(&xs, &rising, 0xABCD, 1_000).unwrap();
        assert!(
            ci_pos.lower_95 > 0.0,
            "rising curve must have positive slope LCB"
        );

        let falling: Vec<Vec<f32>> = rising.into_iter().rev().collect();
        let ci_neg = bootstrap_slope_ci(&xs, &falling, 0xABCD, 1_000).unwrap();
        assert!(
            ci_neg.upper_95 < 0.0,
            "falling curve must have negative slope UCB"
        );
    }

    #[test]
    fn hierarchical_paired_ci_wraps_binn_learn_bootstrap() {
        let pair = PairedPredictions {
            labels: vec![0, 1, 0, 1, 0, 1, 0, 1],
            hidden: vec![0, 1, 0, 1, 0, 1, 0, 1],
            input_only: vec![0, 0, 0, 0, 0, 0, 0, 0],
        };
        let (ci, summary) = hierarchical_paired_ci(&[pair.clone(), pair], 42, 200).unwrap();
        assert!((ci.point - summary.mean_hidden_minus_input).abs() < 1e-6);
        assert_eq!(ci.lower_95, summary.lower_95);
        assert_eq!(ci.upper_95, summary.upper_95);
        assert!(ci.lower_95 > 0.0);
    }
}
