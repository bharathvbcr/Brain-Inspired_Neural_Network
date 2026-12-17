//! Standalone statistical verdict engine for unified [`SeedMetricRecord`] JSONL logs.
//!
//! Pure Rust (zero external serialization crates) implementing:
//! - Key-value preregistered `.gate` specification parsing
//! - Deterministic paired bootstrap via [`binn_core::Rng`] seeded from config hash + protocol version
//! - Hierarchical bootstrap via [`binn_learn::hierarchical_bootstrap`] when per-example predictions exist
//! - Small-sample Student-t confidence intervals
//! - Shared dataset / deletion-mask seed replication auditing
//! - Direct ingestion of both [`SeedMetricRecord`] JSONL files and legacy `shd-cal-cell-v1` directories

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use binn_core::Rng;
use binn_learn::{hierarchical_bootstrap, EquivalenceSummary, PairedPredictions};

use crate::logging::{json_escape, mini_json, SeedMetricLog, SeedMetricRecord};

/// Inclusive seed range (`start..=end`) used by `allowed_seeds` / `forbidden_seeds`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeedRange {
    pub start: u64,
    pub end: u64,
}

impl SeedRange {
    pub fn contains(self, seed: u64) -> bool {
        seed >= self.start && seed <= self.end
    }
}

/// Comparison direction for a preregistered gate check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Greater,
    GreaterEq,
    Less,
    LessEq,
    AbsLess,
}

impl Direction {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "greater" | ">" | "gt" => Ok(Self::Greater),
            "greater_eq" | ">=" | "ge" => Ok(Self::GreaterEq),
            "less" | "<" | "lt" => Ok(Self::Less),
            "less_eq" | "<=" | "le" => Ok(Self::LessEq),
            "abs_less" | "abs<" => Ok(Self::AbsLess),
            other => Err(format!("unknown direction `{other}`")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Greater => ">",
            Self::GreaterEq => ">=",
            Self::Less => "<",
            Self::LessEq => "<=",
            Self::AbsLess => "|x| <",
        }
    }

    pub fn satisfies_value(self, value: f64, threshold: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        match self {
            Self::Greater => value > threshold,
            Self::GreaterEq => value >= threshold,
            Self::Less => value < threshold,
            Self::LessEq => value <= threshold,
            Self::AbsLess => value.abs() < threshold,
        }
    }

    pub fn satisfies_interval(self, lower: f64, upper: f64, threshold: f64) -> bool {
        if !lower.is_finite() || !upper.is_finite() {
            return false;
        }
        match self {
            Self::Greater => lower > threshold,
            Self::GreaterEq => lower >= threshold,
            Self::Less => upper < threshold,
            Self::LessEq => upper <= threshold,
            Self::AbsLess => lower > -threshold && upper < threshold,
        }
    }
}

/// Kind of statistical check in a `.gate` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckKind {
    MeanFloor,
    PairedDiff,
    PairedDiffCount,
    PairedDidCount,
    PairedDidDescriptive,
    HierarchicalEquivalence,
}

impl CheckKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mean_floor" => Ok(Self::MeanFloor),
            "paired_diff" => Ok(Self::PairedDiff),
            "paired_diff_count" => Ok(Self::PairedDiffCount),
            "paired_did_count" => Ok(Self::PairedDidCount),
            "paired_did_descriptive" => Ok(Self::PairedDidDescriptive),
            "hierarchical_equivalence" => Ok(Self::HierarchicalEquivalence),
            other => Err(format!("unknown check kind `{other}`")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MeanFloor => "mean_floor",
            Self::PairedDiff => "paired_diff",
            Self::PairedDiffCount => "paired_diff_count",
            Self::PairedDidCount => "paired_did_count",
            Self::PairedDidDescriptive => "paired_did_descriptive",
            Self::HierarchicalEquivalence => "hierarchical_equivalence",
        }
    }
}

/// Single preregistered check clause inside a [`GateSpec`].
#[derive(Clone, Debug, PartialEq)]
pub struct GateCheck {
    pub name: String,
    pub kind: CheckKind,
    pub metric: String,
    pub direction: Direction,
    pub threshold: f64,
    pub arm: Option<String>,
    pub arm_a: Option<String>,
    pub arm_b: Option<String>,
    pub arm_a_intact: Option<String>,
    pub arm_a_perturbed: Option<String>,
    pub arm_b_intact: Option<String>,
    pub arm_b_perturbed: Option<String>,
    pub min_passing_pairs: Option<usize>,
    pub require_ci: bool,
    pub is_precondition: bool,
    pub depends_on: Option<String>,
    pub descriptive: bool,
}

impl GateCheck {
    fn new(name: String) -> Self {
        Self {
            name,
            kind: CheckKind::PairedDiff,
            metric: "accuracy".to_string(),
            direction: Direction::GreaterEq,
            threshold: 0.0,
            arm: None,
            arm_a: None,
            arm_b: None,
            arm_a_intact: None,
            arm_a_perturbed: None,
            arm_b_intact: None,
            arm_b_perturbed: None,
            min_passing_pairs: None,
            require_ci: true,
            is_precondition: false,
            depends_on: None,
            descriptive: false,
        }
    }
}

/// Parsed `.gate` specification.
#[derive(Clone, Debug, PartialEq)]
pub struct GateSpec {
    pub gate_id: String,
    pub experiment: Option<String>,
    pub protocol_version: u64,
    pub min_seeds: usize,
    pub bootstrap_draws: usize,
    pub alpha: f64,
    pub allowed_seeds: Vec<SeedRange>,
    pub forbidden_seeds: Vec<SeedRange>,
    pub require_valid_cells: bool,
    pub required_hidden: Option<usize>,
    pub checks: Vec<GateCheck>,
}

impl GateSpec {
    /// Load and parse a `.gate` file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read gate {}: {e}", path.display()))?;
        Self::parse(&text)
    }

    /// Parse a key-value `.gate` specification in pure Rust.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut gate_id: Option<String> = None;
        let mut experiment: Option<String> = None;
        let mut protocol_version: u64 = 1;
        let mut min_seeds: usize = 10;
        let mut bootstrap_draws: usize = 2000;
        let mut alpha: f64 = 0.05;
        let mut allowed_seeds: Vec<SeedRange> = Vec::new();
        let mut forbidden_seeds: Vec<SeedRange> = Vec::new();
        let mut require_valid_cells = false;
        let mut required_hidden: Option<usize> = None;
        let mut checks: Vec<GateCheck> = Vec::new();
        let mut current_check: Option<GateCheck> = None;

        for (idx, raw) in text.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = strip_comment(raw).trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                if let Some(check) = current_check.take() {
                    checks.push(check);
                }
                let header = &trimmed[1..trimmed.len() - 1].trim();
                let name = header.strip_prefix("check.").ok_or_else(|| {
                    format!("line {line_no}: expected [check.<name>], got [{header}]")
                })?;
                if name.is_empty() {
                    return Err(format!("line {line_no}: empty check name"));
                }
                current_check = Some(GateCheck::new(name.to_string()));
                continue;
            }
            let (key, val) = trimmed.split_once('=').ok_or_else(|| {
                format!("line {line_no}: expected `key = value`, got `{trimmed}`")
            })?;
            let key = key.trim();
            let val = val.trim().trim_matches('"');

            if let Some(ref mut check) = current_check {
                match key {
                    "kind" => check.kind = CheckKind::parse(val)?,
                    "metric" => check.metric = val.to_string(),
                    "direction" => check.direction = Direction::parse(val)?,
                    "threshold" => {
                        check.threshold = val
                            .parse::<f64>()
                            .map_err(|_| format!("line {line_no}: invalid threshold `{val}`"))?;
                    }
                    "arm" => check.arm = Some(val.to_string()),
                    "arm_a" => check.arm_a = Some(val.to_string()),
                    "arm_b" => check.arm_b = Some(val.to_string()),
                    "arm_a_intact" => check.arm_a_intact = Some(val.to_string()),
                    "arm_a_perturbed" => check.arm_a_perturbed = Some(val.to_string()),
                    "arm_b_intact" => check.arm_b_intact = Some(val.to_string()),
                    "arm_b_perturbed" => check.arm_b_perturbed = Some(val.to_string()),
                    "min_passing_pairs" => {
                        check.min_passing_pairs = Some(val.parse::<usize>().map_err(|_| {
                            format!("line {line_no}: invalid min_passing_pairs `{val}`")
                        })?);
                    }
                    "require_ci" => check.require_ci = parse_bool(val, line_no)?,
                    "is_precondition" => check.is_precondition = parse_bool(val, line_no)?,
                    "depends_on" => check.depends_on = Some(val.to_string()),
                    "descriptive" => check.descriptive = parse_bool(val, line_no)?,
                    other => {
                        return Err(format!(
                            "line {line_no}: unknown check key `{other}` in [check.{}]",
                            check.name
                        ));
                    }
                }
            } else {
                match key {
                    "gate_id" => gate_id = Some(val.to_string()),
                    "experiment" => experiment = Some(val.to_string()),
                    "protocol_version" => {
                        protocol_version = val.parse::<u64>().map_err(|_| {
                            format!("line {line_no}: invalid protocol_version `{val}`")
                        })?;
                    }
                    "min_seeds" => {
                        min_seeds = val
                            .parse::<usize>()
                            .map_err(|_| format!("line {line_no}: invalid min_seeds `{val}`"))?;
                    }
                    "bootstrap_draws" => {
                        bootstrap_draws = val.parse::<usize>().map_err(|_| {
                            format!("line {line_no}: invalid bootstrap_draws `{val}`")
                        })?;
                    }
                    "alpha" => {
                        alpha = val
                            .parse::<f64>()
                            .map_err(|_| format!("line {line_no}: invalid alpha `{val}`"))?;
                    }
                    "allowed_seeds" => allowed_seeds = parse_seed_ranges(val, line_no)?,
                    "forbidden_seeds" => forbidden_seeds = parse_seed_ranges(val, line_no)?,
                    "require_valid_cells" => require_valid_cells = parse_bool(val, line_no)?,
                    "required_hidden" => {
                        required_hidden = Some(val.parse::<usize>().map_err(|_| {
                            format!("line {line_no}: invalid required_hidden `{val}`")
                        })?);
                    }
                    other => return Err(format!("line {line_no}: unknown gate key `{other}`")),
                }
            }
        }
        if let Some(check) = current_check.take() {
            checks.push(check);
        }
        let gate_id = gate_id.ok_or_else(|| "gate spec missing required `gate_id`".to_string())?;
        if bootstrap_draws < 100 {
            return Err("gate spec `bootstrap_draws` must be at least 100".to_string());
        }
        if !(alpha > 0.0 && alpha < 0.5) {
            return Err(format!(
                "gate spec `alpha` must be in (0, 0.5), got {alpha}"
            ));
        }
        if checks.is_empty() {
            return Err("gate spec must define at least one [check.<name>] section".to_string());
        }
        Ok(Self {
            gate_id,
            experiment,
            protocol_version,
            min_seeds,
            bootstrap_draws,
            alpha,
            allowed_seeds,
            forbidden_seeds,
            require_valid_cells,
            required_hidden,
            checks,
        })
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '#' | ';' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_bool(val: &str, line_no: usize) -> Result<bool, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        other => Err(format!("line {line_no}: invalid boolean `{other}`")),
    }
}

fn parse_seed_ranges(val: &str, line_no: usize) -> Result<Vec<SeedRange>, String> {
    let mut out = Vec::new();
    for part in val.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once("..=") {
            let start = a
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("line {line_no}: invalid range start `{a}`"))?;
            let end = b
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("line {line_no}: invalid range end `{b}`"))?;
            if start > end {
                return Err(format!("line {line_no}: inverted seed range `{part}`"));
            }
            out.push(SeedRange { start, end });
        } else {
            let single = part
                .parse::<u64>()
                .map_err(|_| format!("line {line_no}: invalid seed `{part}`"))?;
            out.push(SeedRange {
                start: single,
                end: single,
            });
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Statistical intervals: paired bootstrap, Student-t, hierarchical bootstrap
// ---------------------------------------------------------------------------

/// Percentile bootstrap confidence interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BootstrapInterval {
    pub mean: f64,
    pub lower: f64,
    pub upper: f64,
    pub draws: usize,
    pub seed: u64,
}

/// Small-sample Student-t confidence interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudentTInterval {
    pub mean: f64,
    pub se: f64,
    pub df: usize,
    pub t_crit: f64,
    pub lower: f64,
    pub upper: f64,
}

/// Deterministic FNV-1a 64-bit seed derivation from config hash, protocol version, and check name.
pub fn derive_bootstrap_seed(config_hash: &str, protocol_version: u64, label: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mix_byte = |h: &mut u64, b: u8| {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for &b in config_hash.as_bytes() {
        mix_byte(&mut hash, b);
    }
    mix_byte(&mut hash, 0xFF);
    for b in protocol_version.to_le_bytes() {
        mix_byte(&mut hash, b);
    }
    mix_byte(&mut hash, 0xFE);
    for &b in label.as_bytes() {
        mix_byte(&mut hash, b);
    }
    if hash == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        hash
    }
}

/// Deterministic paired/one-sample percentile bootstrap using [`binn_core::Rng`].
pub fn paired_bootstrap(values: &[f64], seed: u64, draws: usize, alpha: f64) -> BootstrapInterval {
    if values.is_empty() || draws == 0 {
        return BootstrapInterval {
            mean: f64::NAN,
            lower: f64::NAN,
            upper: f64::NAN,
            draws,
            seed,
        };
    }
    let n = values.len();
    let point_mean = values.iter().sum::<f64>() / n as f64;
    let mut rng = Rng::new(seed ^ 0xB007_57A9_0000_0002);
    let mut means = Vec::with_capacity(draws);
    for _ in 0..draws {
        let mut acc = 0.0_f64;
        for _ in 0..n {
            acc += values[rng.gen_index(n)];
        }
        means.push(acc / n as f64);
    }
    means.sort_by(f64::total_cmp);
    let lower = percentile_f64(&means, alpha / 2.0);
    let upper = percentile_f64(&means, 1.0 - alpha / 2.0);
    BootstrapInterval {
        mean: point_mean,
        lower,
        upper,
        draws,
        seed,
    }
}

fn percentile_f64(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let q = q.clamp(0.0, 1.0);
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f64;
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Two-sided Student-t confidence interval at significance level `alpha`.
pub fn student_t_interval(values: &[f64], alpha: f64) -> StudentTInterval {
    let n = values.len();
    if n == 0 {
        return StudentTInterval {
            mean: f64::NAN,
            se: f64::NAN,
            df: 0,
            t_crit: f64::NAN,
            lower: f64::NAN,
            upper: f64::NAN,
        };
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    if n < 2 {
        return StudentTInterval {
            mean,
            se: f64::NAN,
            df: 0,
            t_crit: f64::NAN,
            lower: f64::NAN,
            upper: f64::NAN,
        };
    }
    let df = n - 1;
    let var = values
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / df as f64;
    let se = (var / n as f64).sqrt();
    let t_crit = student_t_critical(df, alpha);
    let half = t_crit * se;
    StudentTInterval {
        mean,
        se,
        df,
        t_crit,
        lower: mean - half,
        upper: mean + half,
    }
}

/// Two-sided Student-t critical value `t_{df, 1 - alpha/2}`.
///
/// Uses exact tabulated values for `df = 1..=30` at standard alphas (`0.05`, `0.01`, `0.10`)
/// and a 4-term Cornish-Fisher asymptotic expansion for `df > 30` or arbitrary `alpha`.
pub fn student_t_critical(df: usize, alpha: f64) -> f64 {
    if df == 0 {
        return f64::NAN;
    }
    // Exact two-sided critical values for alpha = 0.05 (95% CI), df = 1..=30.
    const T_95: [f64; 30] = [
        12.7062047364,
        4.3026527299,
        3.1824463053,
        2.7764451052,
        2.5705818366,
        2.4469118488,
        2.3646242510,
        2.3060041350,
        2.2621571627,
        2.2281388520,
        2.2009851601,
        2.1788128297,
        2.1603686565,
        2.1447866879,
        2.1314495456,
        2.1199052992,
        2.1098155778,
        2.1009220402,
        2.0930240544,
        2.0859634473,
        2.0796138447,
        2.0738730679,
        2.0686576104,
        2.0638985616,
        2.0595385528,
        2.0555294386,
        2.0518305165,
        2.0484071418,
        2.0452296421,
        2.0422724563,
    ];
    // Exact two-sided critical values for alpha = 0.01 (99% CI), df = 1..=30.
    const T_99: [f64; 30] = [
        63.6567411629,
        9.9248432009,
        5.8409092998,
        4.6040948714,
        4.0321429836,
        3.7074280213,
        3.4994832974,
        3.3553873313,
        3.2498355440,
        3.1692726672,
        3.1058065132,
        3.0545395883,
        3.0122758382,
        2.9768427341,
        2.9467128833,
        2.9207816223,
        2.8982305196,
        2.8784404727,
        2.8609346064,
        2.8453397098,
        2.8313595580,
        2.8187560606,
        2.8073356838,
        2.7969395048,
        2.7874358136,
        2.7787145333,
        2.7706829571,
        2.7632624555,
        2.7563859037,
        2.7499956536,
    ];
    // Exact two-sided critical values for alpha = 0.10 (90% CI), df = 1..=30.
    const T_90: [f64; 30] = [
        6.3137515148,
        2.9199855804,
        2.3533634348,
        2.1318467813,
        2.0150483727,
        1.9431802804,
        1.8945786051,
        1.8595480375,
        1.8331129327,
        1.8124611228,
        1.7958848187,
        1.7822875556,
        1.7709333960,
        1.7613101358,
        1.7530503557,
        1.7458836763,
        1.7396067261,
        1.7340636066,
        1.7291328115,
        1.7247182429,
        1.7207429028,
        1.7171443744,
        1.7138715277,
        1.7108820799,
        1.7081407613,
        1.7056179198,
        1.7032884457,
        1.7011309343,
        1.6991270265,
        1.6972608866,
    ];

    if df <= 30 {
        if (alpha - 0.05).abs() < 1e-9 {
            return T_95[df - 1];
        }
        if (alpha - 0.01).abs() < 1e-9 {
            return T_99[df - 1];
        }
        if (alpha - 0.10).abs() < 1e-9 {
            return T_90[df - 1];
        }
    }

    let z = normal_quantile(1.0 - alpha / 2.0);
    let v = df as f64;
    let z2 = z * z;
    let z3 = z2 * z;
    let z5 = z3 * z2;
    let z7 = z5 * z2;
    let g1 = (z3 + z) / 4.0;
    let g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0;
    let g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / 384.0;
    z + g1 / v + g2 / (v * v) + g3 / (v * v * v)
}

/// Acklam's rational approximation to the standard normal inverse CDF (error < 1.15e-9).
fn normal_quantile(p: f64) -> f64 {
    let p = p.clamp(1e-15, 1.0 - 1e-15);
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.38357751867269e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

// ---------------------------------------------------------------------------
// Verdict outcomes and evaluation
// ---------------------------------------------------------------------------

/// Status of an individual check clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckStatus {
    Pass,
    Fail,
    Pilot,
    NotEvaluable,
    Descriptive,
}

impl CheckStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "MET",
            Self::Fail => "NOT_MET",
            Self::Pilot => "PILOT",
            Self::NotEvaluable => "NOT_EVALUABLE",
            Self::Descriptive => "DESCRIPTIVE",
        }
    }
}

/// Overall gate verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverallVerdict {
    Pass,
    Fail,
    Pilot,
    NotEvaluable,
}

impl OverallVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Pilot => "PILOT",
            Self::NotEvaluable => "NOT_EVALUABLE",
        }
    }
}

/// Warning emitted when multiple training seeds share a single frozen dataset or deletion-mask seed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedSeedWarning {
    pub scope: String,
    pub n_training_seeds: usize,
    pub shared_dataset_seed: u64,
    pub message: String,
}

/// Evaluated outcome for one [`GateCheck`].
#[derive(Clone, Debug, PartialEq)]
pub struct CheckOutcome {
    pub name: String,
    pub kind: CheckKind,
    pub metric: String,
    pub direction: Direction,
    pub threshold: f64,
    pub n_pairs: usize,
    pub passing_pairs: Option<usize>,
    pub required_pairs: Option<usize>,
    pub bootstrap: Option<BootstrapInterval>,
    pub student_t: Option<StudentTInterval>,
    pub hierarchical: Option<EquivalenceSummary>,
    pub status: CheckStatus,
    pub note: String,
}

/// Complete auditable report produced by `binn-verdict`.
#[derive(Clone, Debug, PartialEq)]
pub struct VerdictReport {
    pub gate_id: String,
    pub experiment_id: String,
    pub config_hash: String,
    pub protocol_version: u64,
    pub total_records_loaded: usize,
    pub records_retained: usize,
    pub records_filtered_seed: usize,
    pub records_filtered_invalid: usize,
    pub distinct_training_seeds: usize,
    pub distinct_dataset_seeds: usize,
    pub min_seeds_required: usize,
    pub overall: OverallVerdict,
    pub shared_seed_warnings: Vec<SharedSeedWarning>,
    pub checks: Vec<CheckOutcome>,
}

/// Evaluate `records` against `gate` deterministically.
pub fn evaluate_gate(
    records: &[SeedMetricRecord],
    gate: &GateSpec,
) -> Result<VerdictReport, String> {
    let total_records_loaded = records.len();
    let mut retained: Vec<&SeedMetricRecord> = Vec::new();
    let mut records_filtered_seed = 0usize;
    let mut records_filtered_invalid = 0usize;

    // Index collision check per (arm, training_seed).
    let mut seen_keys: BTreeSet<(&str, u64)> = BTreeSet::new();

    for rec in records {
        if let Some(ref exp) = gate.experiment {
            if &rec.experiment_id != exp {
                continue;
            }
        }
        if gate
            .forbidden_seeds
            .iter()
            .any(|r| r.contains(rec.training_seed))
        {
            records_filtered_seed += 1;
            continue;
        }
        if !gate.allowed_seeds.is_empty()
            && !gate
                .allowed_seeds
                .iter()
                .any(|r| r.contains(rec.training_seed))
        {
            records_filtered_seed += 1;
            continue;
        }
        if let Some(req_h) = gate.required_hidden {
            if let Some(h_str) = rec.metadata.get("hidden") {
                if h_str.parse::<usize>().ok() != Some(req_h) {
                    records_filtered_invalid += 1;
                    continue;
                }
            }
        }
        if gate.require_valid_cells
            && rec.metadata.get("valid").map(String::as_str) == Some("false")
        {
            records_filtered_invalid += 1;
            continue;
        }
        if !seen_keys.insert((rec.arm.as_str(), rec.training_seed)) {
            return Err(format!(
                "INDEX COLLISION: duplicate (arm=`{}`, training_seed={}) in log",
                rec.arm, rec.training_seed
            ));
        }
        retained.push(rec);
    }

    let config_hash = retained
        .first()
        .map(|r| r.config_hash.clone())
        .unwrap_or_else(|| "none".to_string());
    let experiment_id = gate
        .experiment
        .clone()
        .or_else(|| retained.first().map(|r| r.experiment_id.clone()))
        .unwrap_or_else(|| "unknown".to_string());
    let protocol_version = retained
        .first()
        .map(|r| r.protocol_version)
        .unwrap_or(gate.protocol_version);

    let training_seeds: BTreeSet<u64> = retained.iter().map(|r| r.training_seed).collect();
    let dataset_seeds: BTreeSet<u64> = retained.iter().map(|r| r.dataset_seed).collect();

    // Shared dataset/deletion-mask seed audit (overall + per arm).
    let shared_seed_warnings = audit_shared_dataset_seeds(&retained);

    // Group retained records by arm -> (training_seed -> record).
    let mut by_arm: BTreeMap<&str, BTreeMap<u64, &SeedMetricRecord>> = BTreeMap::new();
    for rec in &retained {
        by_arm
            .entry(rec.arm.as_str())
            .or_default()
            .insert(rec.training_seed, *rec);
    }

    let is_pilot = training_seeds.len() < gate.min_seeds;
    let mut outcomes: Vec<CheckOutcome> = Vec::with_capacity(gate.checks.len());
    let mut status_by_name: BTreeMap<String, CheckStatus> = BTreeMap::new();

    for check in &gate.checks {
        let dep_blocked = check
            .depends_on
            .as_ref()
            .and_then(|dep| match status_by_name.get(dep) {
                Some(CheckStatus::Pass) => None,
                Some(other) => Some(format!("precondition `{dep}` was {}", other.as_str())),
                None => Some(format!("precondition `{dep}` not found")),
            });

        let boot_seed = derive_bootstrap_seed(&config_hash, protocol_version, &check.name);
        let outcome = evaluate_single_check(
            check,
            &by_arm,
            gate,
            boot_seed,
            is_pilot,
            dep_blocked.as_deref(),
        );
        status_by_name.insert(check.name.clone(), outcome.status);
        outcomes.push(outcome);
    }

    let overall = compute_overall_verdict(&outcomes, retained.is_empty(), is_pilot);

    Ok(VerdictReport {
        gate_id: gate.gate_id.clone(),
        experiment_id,
        config_hash,
        protocol_version,
        total_records_loaded,
        records_retained: retained.len(),
        records_filtered_seed,
        records_filtered_invalid,
        distinct_training_seeds: training_seeds.len(),
        distinct_dataset_seeds: dataset_seeds.len(),
        min_seeds_required: gate.min_seeds,
        overall,
        shared_seed_warnings,
        checks: outcomes,
    })
}

fn audit_shared_dataset_seeds(retained: &[&SeedMetricRecord]) -> Vec<SharedSeedWarning> {
    let mut warnings = Vec::new();
    let mut per_arm: BTreeMap<&str, (BTreeSet<u64>, BTreeSet<u64>)> = BTreeMap::new();
    let mut all_train = BTreeSet::new();
    let mut all_data = BTreeSet::new();

    for rec in retained {
        all_train.insert(rec.training_seed);
        all_data.insert(rec.dataset_seed);
        let entry = per_arm.entry(rec.arm.as_str()).or_default();
        entry.0.insert(rec.training_seed);
        entry.1.insert(rec.dataset_seed);
    }

    if all_train.len() >= 2 && all_data.len() == 1 {
        let shared = *all_data.iter().next().unwrap();
        warnings.push(SharedSeedWarning {
            scope: "all_arms".to_string(),
            n_training_seeds: all_train.len(),
            shared_dataset_seed: shared,
            message: format!(
                "SHARED_DATASET_SEED: all {} training seeds share 1 frozen dataset/mask seed ({shared}); \
                 variance measures training variation only, not independent dataset or mask sampling.",
                all_train.len()
            ),
        });
    } else {
        for (arm, (t_seeds, d_seeds)) in per_arm {
            if t_seeds.len() >= 2 && d_seeds.len() == 1 {
                let shared = *d_seeds.iter().next().unwrap();
                // Skip intact arms with dataset_seed == 0 when other arms have explicit mask seeds
                // unless the arm itself is a perturbed/non-intact arm.
                if shared == 0 && arm.ends_with(":intact") {
                    continue;
                }
                warnings.push(SharedSeedWarning {
                    scope: arm.to_string(),
                    n_training_seeds: t_seeds.len(),
                    shared_dataset_seed: shared,
                    message: format!(
                        "SHARED_DATASET_SEED [{arm}]: {} training seeds share 1 frozen dataset/mask seed ({shared}); \
                         variance measures training variation only, not independent dataset or mask sampling.",
                        t_seeds.len()
                    ),
                });
            }
        }
    }
    warnings
}

fn compute_overall_verdict(
    outcomes: &[CheckOutcome],
    empty: bool,
    is_pilot: bool,
) -> OverallVerdict {
    if empty {
        return OverallVerdict::NotEvaluable;
    }
    let non_desc: Vec<&CheckOutcome> = outcomes
        .iter()
        .filter(|o| o.status != CheckStatus::Descriptive)
        .collect();
    if non_desc.is_empty() {
        return if is_pilot {
            OverallVerdict::Pilot
        } else {
            OverallVerdict::Pass
        };
    }
    if is_pilot {
        return OverallVerdict::Pilot;
    }
    if non_desc
        .iter()
        .any(|o| o.status == CheckStatus::NotEvaluable)
    {
        return OverallVerdict::NotEvaluable;
    }
    if non_desc.iter().any(|o| o.status == CheckStatus::Fail) {
        return OverallVerdict::Fail;
    }
    OverallVerdict::Pass
}

fn evaluate_single_check(
    check: &GateCheck,
    by_arm: &BTreeMap<&str, BTreeMap<u64, &SeedMetricRecord>>,
    gate: &GateSpec,
    boot_seed: u64,
    is_pilot: bool,
    dep_blocked: Option<&str>,
) -> CheckOutcome {
    if let Some(reason) = dep_blocked {
        return CheckOutcome {
            name: check.name.clone(),
            kind: check.kind,
            metric: check.metric.clone(),
            direction: check.direction,
            threshold: check.threshold,
            n_pairs: 0,
            passing_pairs: None,
            required_pairs: check.min_passing_pairs,
            bootstrap: None,
            student_t: None,
            hierarchical: None,
            status: if check.descriptive {
                CheckStatus::Descriptive
            } else {
                CheckStatus::NotEvaluable
            },
            note: format!("blocked: {reason}"),
        };
    }

    match check.kind {
        CheckKind::MeanFloor => eval_mean_floor(check, by_arm, gate, boot_seed, is_pilot),
        CheckKind::PairedDiff => eval_paired_diff(check, by_arm, gate, boot_seed, is_pilot),
        CheckKind::PairedDiffCount => {
            eval_paired_diff_count(check, by_arm, gate, boot_seed, is_pilot)
        }
        CheckKind::PairedDidCount | CheckKind::PairedDidDescriptive => {
            eval_paired_did(check, by_arm, gate, boot_seed, is_pilot)
        }
        CheckKind::HierarchicalEquivalence => {
            eval_hierarchical(check, by_arm, gate, boot_seed, is_pilot)
        }
    }
}

fn eval_mean_floor(
    check: &GateCheck,
    by_arm: &BTreeMap<&str, BTreeMap<u64, &SeedMetricRecord>>,
    gate: &GateSpec,
    boot_seed: u64,
    is_pilot: bool,
) -> CheckOutcome {
    let Some(ref arm_name) = check.arm else {
        return missing_spec(check, "missing `arm` field");
    };
    let Some(arm_map) = by_arm.get(arm_name.as_str()) else {
        return not_evaluable(check, format!("arm `{arm_name}` not found in log"));
    };
    let values: Vec<f64> = arm_map
        .values()
        .filter_map(|r| r.metrics.get(&check.metric).copied())
        .filter(|v| v.is_finite())
        .collect();
    if values.is_empty() {
        return not_evaluable(
            check,
            format!("no finite `{}` values for arm `{arm_name}`", check.metric),
        );
    }
    let boot = paired_bootstrap(&values, boot_seed, gate.bootstrap_draws, gate.alpha);
    let t_int = student_t_interval(&values, gate.alpha);
    let passed = if check.require_ci {
        check
            .direction
            .satisfies_interval(boot.lower, boot.upper, check.threshold)
            && check
                .direction
                .satisfies_interval(t_int.lower, t_int.upper, check.threshold)
    } else {
        check.direction.satisfies_value(boot.mean, check.threshold)
    };
    let status = finalize_status(check, passed, is_pilot, values.len() < gate.min_seeds);
    CheckOutcome {
        name: check.name.clone(),
        kind: check.kind,
        metric: check.metric.clone(),
        direction: check.direction,
        threshold: check.threshold,
        n_pairs: values.len(),
        passing_pairs: None,
        required_pairs: None,
        bootstrap: Some(boot),
        student_t: Some(t_int),
        hierarchical: None,
        status,
        note: format!("arm `{arm_name}` n={}", values.len()),
    }
}

fn eval_paired_diff(
    check: &GateCheck,
    by_arm: &BTreeMap<&str, BTreeMap<u64, &SeedMetricRecord>>,
    gate: &GateSpec,
    boot_seed: u64,
    is_pilot: bool,
) -> CheckOutcome {
    let (Some(ref arm_a), Some(ref arm_b)) = (&check.arm_a, &check.arm_b) else {
        return missing_spec(check, "paired_diff requires `arm_a` and `arm_b`");
    };
    let (Some(map_a), Some(map_b)) = (by_arm.get(arm_a.as_str()), by_arm.get(arm_b.as_str()))
    else {
        return not_evaluable(check, format!("missing paired arm `{arm_a}` or `{arm_b}`"));
    };
    let shared_seeds = shared_keys(&[map_a, map_b]);
    let mut deltas = Vec::with_capacity(shared_seeds.len());
    let mut pred_pairs = Vec::new();
    for seed in &shared_seeds {
        let ra = map_a[seed];
        let rb = map_b[seed];
        if let (Some(&va), Some(&vb)) =
            (ra.metrics.get(&check.metric), rb.metrics.get(&check.metric))
        {
            if va.is_finite() && vb.is_finite() {
                deltas.push(va - vb);
            }
        }
        if let (Some(ref pa), Some(ref pb), Some(ref labels)) =
            (&ra.predictions, &rb.predictions, &ra.labels)
        {
            if pa.len() == labels.len() && pb.len() == labels.len() && !labels.is_empty() {
                pred_pairs.push(PairedPredictions {
                    labels: labels.clone(),
                    hidden: pa.clone(),
                    input_only: pb.clone(),
                });
            }
        }
    }
    if deltas.is_empty() {
        return not_evaluable(check, format!("no paired seeds for `{arm_a}` vs `{arm_b}`"));
    }
    let boot = paired_bootstrap(&deltas, boot_seed, gate.bootstrap_draws, gate.alpha);
    let t_int = student_t_interval(&deltas, gate.alpha);
    let hier = if !pred_pairs.is_empty() {
        hierarchical_bootstrap(&pred_pairs, boot_seed, gate.bootstrap_draws).ok()
    } else {
        None
    };
    let passed = if check.require_ci {
        check
            .direction
            .satisfies_interval(boot.lower, boot.upper, check.threshold)
            && check
                .direction
                .satisfies_interval(t_int.lower, t_int.upper, check.threshold)
    } else {
        check.direction.satisfies_value(boot.mean, check.threshold)
    };
    let status = finalize_status(check, passed, is_pilot, deltas.len() < gate.min_seeds);
    CheckOutcome {
        name: check.name.clone(),
        kind: check.kind,
        metric: check.metric.clone(),
        direction: check.direction,
        threshold: check.threshold,
        n_pairs: deltas.len(),
        passing_pairs: Some(
            deltas
                .iter()
                .filter(|&&d| check.direction.satisfies_value(d, check.threshold))
                .count(),
        ),
        required_pairs: check.min_passing_pairs,
        bootstrap: Some(boot),
        student_t: Some(t_int),
        hierarchical: hier,
        status,
        note: format!("paired `{arm_a}` - `{arm_b}` n={}", deltas.len()),
    }
}

fn eval_paired_diff_count(
    check: &GateCheck,
    by_arm: &BTreeMap<&str, BTreeMap<u64, &SeedMetricRecord>>,
    gate: &GateSpec,
    boot_seed: u64,
    is_pilot: bool,
) -> CheckOutcome {
    let (Some(ref arm_a), Some(ref arm_b)) = (&check.arm_a, &check.arm_b) else {
        return missing_spec(check, "paired_diff_count requires `arm_a` and `arm_b`");
    };
    let (Some(map_a), Some(map_b)) = (by_arm.get(arm_a.as_str()), by_arm.get(arm_b.as_str()))
    else {
        return not_evaluable(check, format!("missing paired arm `{arm_a}` or `{arm_b}`"));
    };
    let shared_seeds = shared_keys(&[map_a, map_b]);
    let mut deltas = Vec::with_capacity(shared_seeds.len());
    for seed in &shared_seeds {
        if let (Some(&va), Some(&vb)) = (
            map_a[seed].metrics.get(&check.metric),
            map_b[seed].metrics.get(&check.metric),
        ) {
            if va.is_finite() && vb.is_finite() {
                deltas.push(va - vb);
            }
        }
    }
    if deltas.is_empty() {
        return not_evaluable(check, format!("no paired seeds for `{arm_a}` vs `{arm_b}`"));
    }
    let min_pairs = check.min_passing_pairs.unwrap_or(gate.min_seeds);
    let passing = deltas
        .iter()
        .filter(|&&d| check.direction.satisfies_value(d, check.threshold))
        .count();
    let boot = paired_bootstrap(&deltas, boot_seed, gate.bootstrap_draws, gate.alpha);
    let t_int = student_t_interval(&deltas, gate.alpha);
    let passed = deltas.len() >= min_pairs && passing >= min_pairs;
    let status = if check.descriptive {
        CheckStatus::Descriptive
    } else if is_pilot {
        CheckStatus::Pilot
    } else if deltas.len() < min_pairs {
        CheckStatus::NotEvaluable
    } else if passed {
        CheckStatus::Pass
    } else {
        CheckStatus::Fail
    };
    CheckOutcome {
        name: check.name.clone(),
        kind: check.kind,
        metric: check.metric.clone(),
        direction: check.direction,
        threshold: check.threshold,
        n_pairs: deltas.len(),
        passing_pairs: Some(passing),
        required_pairs: Some(min_pairs),
        bootstrap: Some(boot),
        student_t: Some(t_int),
        hierarchical: None,
        status,
        note: format!(
            "paired `{arm_a}` - `{arm_b}`: {passing}/{} satisfy {} {:.4} (min={min_pairs})",
            deltas.len(),
            check.direction.as_str(),
            check.threshold
        ),
    }
}

fn eval_paired_did(
    check: &GateCheck,
    by_arm: &BTreeMap<&str, BTreeMap<u64, &SeedMetricRecord>>,
    gate: &GateSpec,
    boot_seed: u64,
    is_pilot: bool,
) -> CheckOutcome {
    let (Some(ref ai), Some(ref ax), Some(ref bi), Some(ref bx)) = (
        &check.arm_a_intact,
        &check.arm_a_perturbed,
        &check.arm_b_intact,
        &check.arm_b_perturbed,
    ) else {
        return missing_spec(
            check,
            "paired_did requires arm_a_intact, arm_a_perturbed, arm_b_intact, arm_b_perturbed",
        );
    };
    let (Some(mai), Some(max), Some(mbi), Some(mbx)) = (
        by_arm.get(ai.as_str()),
        by_arm.get(ax.as_str()),
        by_arm.get(bi.as_str()),
        by_arm.get(bx.as_str()),
    ) else {
        let note = format!("incomplete DiD quadruple for `{ai}`/`{ax}` vs `{bi}`/`{bx}`");
        return if check.descriptive || check.kind == CheckKind::PairedDidDescriptive {
            CheckOutcome {
                name: check.name.clone(),
                kind: check.kind,
                metric: check.metric.clone(),
                direction: check.direction,
                threshold: check.threshold,
                n_pairs: 0,
                passing_pairs: None,
                required_pairs: check.min_passing_pairs,
                bootstrap: None,
                student_t: None,
                hierarchical: None,
                status: CheckStatus::Descriptive,
                note,
            }
        } else {
            not_evaluable(check, note)
        };
    };

    let shared_seeds = shared_keys(&[mai, max, mbi, mbx]);
    let mut deltas = Vec::with_capacity(shared_seeds.len());
    for seed in &shared_seeds {
        if let (Some(&vai), Some(&vax), Some(&vbi), Some(&vbx)) = (
            mai[seed].metrics.get(&check.metric),
            max[seed].metrics.get(&check.metric),
            mbi[seed].metrics.get(&check.metric),
            mbx[seed].metrics.get(&check.metric),
        ) {
            if vai.is_finite() && vax.is_finite() && vbi.is_finite() && vbx.is_finite() {
                deltas.push((vai - vax) - (vbi - vbx));
            }
        }
    }
    if deltas.is_empty() {
        let note = "no complete seed quadruple".to_string();
        return if check.descriptive || check.kind == CheckKind::PairedDidDescriptive {
            CheckOutcome {
                name: check.name.clone(),
                kind: check.kind,
                metric: check.metric.clone(),
                direction: check.direction,
                threshold: check.threshold,
                n_pairs: 0,
                passing_pairs: None,
                required_pairs: check.min_passing_pairs,
                bootstrap: None,
                student_t: None,
                hierarchical: None,
                status: CheckStatus::Descriptive,
                note,
            }
        } else {
            not_evaluable(check, note)
        };
    }

    let boot = paired_bootstrap(&deltas, boot_seed, gate.bootstrap_draws, gate.alpha);
    let t_int = student_t_interval(&deltas, gate.alpha);
    let is_desc = check.descriptive || check.kind == CheckKind::PairedDidDescriptive;
    let min_pairs = check.min_passing_pairs.unwrap_or(gate.min_seeds);
    let passing = deltas
        .iter()
        .filter(|&&d| check.direction.satisfies_value(d, check.threshold))
        .count();
    let status = if is_desc {
        CheckStatus::Descriptive
    } else if is_pilot {
        CheckStatus::Pilot
    } else if deltas.len() < min_pairs {
        CheckStatus::NotEvaluable
    } else if passing >= min_pairs {
        CheckStatus::Pass
    } else {
        CheckStatus::Fail
    };

    CheckOutcome {
        name: check.name.clone(),
        kind: check.kind,
        metric: check.metric.clone(),
        direction: check.direction,
        threshold: check.threshold,
        n_pairs: deltas.len(),
        passing_pairs: if is_desc { None } else { Some(passing) },
        required_pairs: if is_desc { None } else { Some(min_pairs) },
        bootstrap: Some(boot),
        student_t: Some(t_int),
        hierarchical: None,
        status,
        note: if is_desc {
            format!(
                "descriptive DiD mean={:+.4} (n={})",
                boot.mean,
                deltas.len()
            )
        } else {
            format!(
                "DiD mean={:+.4}, {passing}/{} satisfy {} {:+.4} (min={min_pairs})",
                boot.mean,
                deltas.len(),
                check.direction.as_str(),
                check.threshold
            )
        },
    }
}

fn eval_hierarchical(
    check: &GateCheck,
    by_arm: &BTreeMap<&str, BTreeMap<u64, &SeedMetricRecord>>,
    gate: &GateSpec,
    boot_seed: u64,
    is_pilot: bool,
) -> CheckOutcome {
    let (Some(ref arm_a), Some(ref arm_b)) = (&check.arm_a, &check.arm_b) else {
        return missing_spec(
            check,
            "hierarchical_equivalence requires `arm_a` and `arm_b`",
        );
    };
    let (Some(map_a), Some(map_b)) = (by_arm.get(arm_a.as_str()), by_arm.get(arm_b.as_str()))
    else {
        return not_evaluable(check, format!("missing paired arm `{arm_a}` or `{arm_b}`"));
    };
    let shared_seeds = shared_keys(&[map_a, map_b]);
    let mut pairs = Vec::new();
    let mut deltas = Vec::new();
    for seed in &shared_seeds {
        let ra = map_a[seed];
        let rb = map_b[seed];
        if let (Some(ref pa), Some(ref pb), Some(ref labels)) =
            (&ra.predictions, &rb.predictions, &ra.labels)
        {
            if pa.len() == labels.len() && pb.len() == labels.len() && !labels.is_empty() {
                let pair = PairedPredictions {
                    labels: labels.clone(),
                    hidden: pa.clone(),
                    input_only: pb.clone(),
                };
                deltas.push(f64::from(pair.hidden_minus_input()));
                pairs.push(pair);
            }
        }
    }
    if pairs.is_empty() {
        return not_evaluable(
            check,
            format!("no per-example prediction vectors for `{arm_a}` vs `{arm_b}`"),
        );
    }
    let summary = match hierarchical_bootstrap(&pairs, boot_seed, gate.bootstrap_draws) {
        Ok(s) => s,
        Err(e) => return not_evaluable(check, format!("hierarchical_bootstrap error: {e}")),
    };
    let boot = paired_bootstrap(&deltas, boot_seed, gate.bootstrap_draws, gate.alpha);
    let t_int = student_t_interval(&deltas, gate.alpha);
    let passed = check.direction.satisfies_interval(
        f64::from(summary.lower_95),
        f64::from(summary.upper_95),
        check.threshold,
    );
    let status = finalize_status(check, passed, is_pilot, pairs.len() < gate.min_seeds);
    CheckOutcome {
        name: check.name.clone(),
        kind: check.kind,
        metric: check.metric.clone(),
        direction: check.direction,
        threshold: check.threshold,
        n_pairs: pairs.len(),
        passing_pairs: None,
        required_pairs: None,
        bootstrap: Some(boot),
        student_t: Some(t_int),
        hierarchical: Some(summary),
        status,
        note: format!(
            "hierarchical_bootstrap n_seeds={} mean={:+.4} 95%CI=[{:+.4}, {:+.4}] equiv={} clearly_better={}",
            pairs.len(),
            summary.mean_hidden_minus_input,
            summary.lower_95,
            summary.upper_95,
            summary.equivalent,
            summary.hidden_clearly_better
        ),
    }
}

fn finalize_status(check: &GateCheck, passed: bool, is_pilot: bool, too_few: bool) -> CheckStatus {
    if check.descriptive {
        CheckStatus::Descriptive
    } else if is_pilot || too_few {
        CheckStatus::Pilot
    } else if passed {
        CheckStatus::Pass
    } else {
        CheckStatus::Fail
    }
}

fn missing_spec(check: &GateCheck, msg: &str) -> CheckOutcome {
    not_evaluable(check, format!("invalid gate check spec: {msg}"))
}

fn not_evaluable(check: &GateCheck, note: String) -> CheckOutcome {
    CheckOutcome {
        name: check.name.clone(),
        kind: check.kind,
        metric: check.metric.clone(),
        direction: check.direction,
        threshold: check.threshold,
        n_pairs: 0,
        passing_pairs: None,
        required_pairs: check.min_passing_pairs,
        bootstrap: None,
        student_t: None,
        hierarchical: None,
        status: CheckStatus::NotEvaluable,
        note,
    }
}

fn shared_keys(maps: &[&BTreeMap<u64, &SeedMetricRecord>]) -> Vec<u64> {
    let Some(first) = maps.first() else {
        return Vec::new();
    };
    first
        .keys()
        .copied()
        .filter(|k| maps[1..].iter().all(|m| m.contains_key(k)))
        .collect()
}

// ---------------------------------------------------------------------------
// Input loader: unified SeedMetricRecord JSONL OR legacy shd-cal-cell-v1 dir
// ---------------------------------------------------------------------------

/// Load [`SeedMetricRecord`]s from either a JSONL file or a directory of
/// legacy `shd-cal-cell-v1` JSON files (optionally enriched with a `plan_*.json`
/// file to attach `temporal_seed` as `dataset_seed`).
pub fn load_records_from_path(
    log_path: impl AsRef<Path>,
    plan_path: Option<&Path>,
) -> Result<Vec<SeedMetricRecord>, String> {
    let path = log_path.as_ref();
    if path.is_file() {
        return SeedMetricLog::read_jsonl(path);
    }
    if !path.is_dir() {
        return Err(format!("log path does not exist: {}", path.display()));
    }

    let plan_temporal_seeds = match plan_path {
        Some(p) => load_plan_temporal_seeds(p)?,
        None => {
            // Auto-detect a single plan_*.json inside the directory if present.
            let mut auto = BTreeMap::new();
            if let Ok(entries) = std::fs::read_dir(path) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                        if name.starts_with("plan_") && name.ends_with(".json") {
                            if let Ok(map) = load_plan_temporal_seeds(&p) {
                                auto.extend(map);
                            }
                        }
                    }
                }
            }
            auto
        }
    };

    let mut json_files: Vec<std::path::PathBuf> = std::fs::read_dir(path)
        .map_err(|e| format!("failed to read dir {}: {e}", path.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|e| e.to_str()) == Some("json")
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with("plan_") || n == "manifest.json")
                    .unwrap_or(false)
        })
        .collect();
    json_files.sort();

    let mut records = Vec::new();
    for file in json_files {
        let stem = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let text = std::fs::read_to_string(&file)
            .map_err(|e| format!("failed to read {}: {e}", file.display()))?;
        let Ok(val) = mini_json::parse(&text) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };
        let Some(accuracy) = obj.get("accuracy").and_then(mini_json::JsonValue::as_f64) else {
            continue;
        };
        let wave = stem.split("__").next().unwrap_or("shd").to_string();
        let seed_from_name = extract_seed_from_stem(stem);
        let seed_from_json = obj.get("seed").and_then(mini_json::JsonValue::as_u64);
        let Some(training_seed) = seed_from_name.or(seed_from_json) else {
            continue;
        };
        let arm_raw = obj
            .get("arm")
            .and_then(mini_json::JsonValue::as_str)
            .unwrap_or("unknown");
        let depth = extract_depth_from_stem(stem).or_else(|| {
            let dim = obj.get("attn_dim").and_then(mini_json::JsonValue::as_u64)?;
            let layers = obj
                .get("attn_layers")
                .and_then(mini_json::JsonValue::as_u64)?;
            Some(format!("d{dim}l{layers}"))
        });
        let temporal = obj
            .get("temporal_condition")
            .and_then(mini_json::JsonValue::as_str)
            .unwrap_or("intact");
        let readout = obj
            .get("attn_readout")
            .and_then(mini_json::JsonValue::as_str)
            .unwrap_or("default");

        let mut arm_label = arm_raw.to_string();
        if let Some(ref d) = depth {
            arm_label.push(':');
            arm_label.push_str(d);
        }
        if readout != "default" {
            arm_label.push(':');
            arm_label.push_str(readout);
        }
        arm_label.push(':');
        arm_label.push_str(temporal);

        let dataset_seed = plan_temporal_seeds.get(stem).copied().unwrap_or(0);
        let valid = cell_is_valid(obj);

        let mut rec = SeedMetricRecord::new(
            wave,
            "shd-cal-cell-v1",
            1,
            dataset_seed,
            training_seed,
            arm_label,
        )
        .with_metric("accuracy", accuracy)
        .with_meta("valid", if valid { "true" } else { "false" })
        .with_meta("temporal_condition", temporal);

        if let Some(h) = obj.get("hidden").and_then(mini_json::JsonValue::as_u64) {
            rec = rec.with_meta("hidden", h.to_string());
        }
        if let Some(loss) = obj.get("mean_loss").and_then(mini_json::JsonValue::as_f64) {
            rec = rec.with_metric("mean_loss", loss);
        }
        records.push(rec);
    }
    Ok(records)
}

fn load_plan_temporal_seeds(path: &Path) -> Result<BTreeMap<String, u64>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read plan {}: {e}", path.display()))?;
    let val = mini_json::parse(&text)?;
    let arr = val
        .as_array()
        .ok_or_else(|| format!("plan {} must be a JSON array", path.display()))?;
    let mut map = BTreeMap::new();
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(id) = obj.get("id").and_then(mini_json::JsonValue::as_str) else {
            continue;
        };
        if let Some(ts) = obj
            .get("temporal_seed")
            .and_then(mini_json::JsonValue::as_u64)
        {
            map.insert(id.to_string(), ts);
        }
    }
    Ok(map)
}

fn extract_seed_from_stem(stem: &str) -> Option<u64> {
    let last = stem.rsplit("__").next()?;
    let digits = last.strip_prefix('s')?;
    digits.parse::<u64>().ok()
}

fn extract_depth_from_stem(stem: &str) -> Option<String> {
    for part in stem.split("__") {
        if let Some(rest) = part.strip_prefix('d') {
            if let Some((a, b)) = rest.split_once('l') {
                if !a.is_empty()
                    && !b.is_empty()
                    && a.bytes().all(|c| c.is_ascii_digit())
                    && b.bytes().all(|c| c.is_ascii_digit())
                {
                    return Some(part.to_string());
                }
            }
        }
    }
    None
}

fn cell_is_valid(obj: &BTreeMap<String, mini_json::JsonValue>) -> bool {
    let acc_ok = obj
        .get("accuracy")
        .and_then(mini_json::JsonValue::as_f64)
        .map(f64::is_finite)
        .unwrap_or(false);
    let nf_train = obj
        .get("non_finite_events")
        .and_then(mini_json::JsonValue::as_u64)
        .unwrap_or(0);
    let nf_fwd = obj
        .get("non_finite_forward")
        .and_then(mini_json::JsonValue::as_u64)
        .unwrap_or(0);
    let sat = obj
        .get("saturated_fraction")
        .and_then(mini_json::JsonValue::as_f64)
        .unwrap_or(0.0);
    let silent = obj
        .get("silent_fraction")
        .and_then(mini_json::JsonValue::as_f64)
        .unwrap_or(0.0);
    let classes = obj
        .get("classes_predicted")
        .and_then(mini_json::JsonValue::as_u64)
        .unwrap_or(2);
    let mech_ok = obj
        .get("mechanical_status")
        .and_then(mini_json::JsonValue::as_str)
        .map(|s| s == "COMPLETE")
        .unwrap_or(true);
    let _ = obj
        .get("counts_preserved")
        .and_then(mini_json::JsonValue::as_bool);
    acc_ok
        && mech_ok
        && nf_train == 0
        && nf_fwd == 0
        && sat <= 0.05
        && silent <= 0.95
        && classes >= 2
}

// ---------------------------------------------------------------------------
// Reproducible Markdown and JSONL verdict rendering
// ---------------------------------------------------------------------------

/// Render a deterministic Markdown verdict report.
pub fn render_markdown(report: &VerdictReport) -> String {
    let mut md = String::new();
    let _ = writeln!(&mut md, "# BINN Verdict Report — `{}`\n", report.gate_id);
    let _ = writeln!(
        &mut md,
        "- **Overall verdict:** **{}**",
        report.overall.as_str()
    );
    let _ = writeln!(&mut md, "- **Experiment:** `{}`", report.experiment_id);
    let _ = writeln!(&mut md, "- **Config hash:** `{}`", report.config_hash);
    let _ = writeln!(
        &mut md,
        "- **Protocol version:** {}",
        report.protocol_version
    );
    let _ = writeln!(
        &mut md,
        "- **Records:** {} retained / {} loaded (filtered seed={}, invalid={})",
        report.records_retained,
        report.total_records_loaded,
        report.records_filtered_seed,
        report.records_filtered_invalid
    );
    let _ = writeln!(
        &mut md,
        "- **Seeds:** {} distinct training seeds (floor={}), {} distinct dataset/mask seeds\n",
        report.distinct_training_seeds, report.min_seeds_required, report.distinct_dataset_seeds
    );

    if report.overall == OverallVerdict::Pilot {
        let _ = writeln!(
            &mut md,
            "> **PILOT**: training seed count ({}) is below the preregistered floor ({}). \
             Statistical gates are reported for diagnostics only.\n",
            report.distinct_training_seeds, report.min_seeds_required
        );
    }

    if !report.shared_seed_warnings.is_empty() {
        let _ = writeln!(&mut md, "## Replication Warnings\n");
        for w in &report.shared_seed_warnings {
            let _ = writeln!(&mut md, "- WARNING: {}", w.message);
        }
        md.push('\n');
    }

    let _ = writeln!(&mut md, "## Gate Checks\n");
    let _ = writeln!(
        &mut md,
        "| Check | Kind | Status | n | Mean | Bootstrap CI | Student-t CI | Pairs | Note |"
    );
    let _ = writeln!(&mut md, "|---|---|---|---:|---:|---|---|---|---|");
    for c in &report.checks {
        let mean_str = c
            .bootstrap
            .map(|b| format!("{:+.4}", b.mean))
            .unwrap_or_else(|| "—".to_string());
        let boot_str = c
            .bootstrap
            .map(|b| format!("[{:+.4}, {:+.4}]", b.lower, b.upper))
            .unwrap_or_else(|| "—".to_string());
        let t_str = c
            .student_t
            .map(|t| {
                if t.lower.is_finite() && t.upper.is_finite() {
                    format!("[{:+.4}, {:+.4}] (df={})", t.lower, t.upper, t.df)
                } else {
                    "n/a".to_string()
                }
            })
            .unwrap_or_else(|| "—".to_string());
        let pairs_str = match (c.passing_pairs, c.required_pairs) {
            (Some(p), Some(req)) => format!("{p}/{} (min {req})", c.n_pairs),
            (Some(p), None) => format!("{p}/{}", c.n_pairs),
            _ => "—".to_string(),
        };
        let _ = writeln!(
            &mut md,
            "| `{}` | `{}` | **{}** | {} | {} | {} | {} | {} | {} |",
            c.name,
            c.kind.as_str(),
            c.status.as_str(),
            c.n_pairs,
            mean_str,
            boot_str,
            t_str,
            pairs_str,
            c.note
        );
    }
    md
}

/// Render a deterministic JSONL verdict summary (one line per check + one overall summary line).
pub fn render_jsonl(report: &VerdictReport) -> String {
    let mut out = String::new();
    for c in &report.checks {
        let _ = write!(
            &mut out,
            r#"{{"type":"verdict_check","gate_id":"{}","check":"{}","kind":"{}","status":"{}","n_pairs":{}"#,
            json_escape(&report.gate_id),
            json_escape(&c.name),
            c.kind.as_str(),
            c.status.as_str(),
            c.n_pairs
        );
        if let Some(p) = c.passing_pairs {
            let _ = write!(&mut out, r#","passing_pairs":{p}"#);
        }
        if let Some(req) = c.required_pairs {
            let _ = write!(&mut out, r#","required_pairs":{req}"#);
        }
        if let Some(b) = c.bootstrap {
            let _ = write!(
                &mut out,
                r#","mean":{:.9},"bootstrap_lower":{:.9},"bootstrap_upper":{:.9},"bootstrap_seed":{}"#,
                b.mean, b.lower, b.upper, b.seed
            );
        }
        if let Some(t) = c.student_t {
            if t.lower.is_finite() && t.upper.is_finite() {
                let _ = write!(
                    &mut out,
                    r#","student_t_lower":{:.9},"student_t_upper":{:.9},"student_t_df":{}"#,
                    t.lower, t.upper, t.df
                );
            }
        }
        if let Some(h) = c.hierarchical {
            let _ = write!(
                &mut out,
                r#","hierarchical_mean":{:.9},"hierarchical_lower":{:.9},"hierarchical_upper":{:.9},"hierarchical_equivalent":{},"hierarchical_clearly_better":{}"#,
                h.mean_hidden_minus_input,
                h.lower_95,
                h.upper_95,
                h.equivalent,
                h.hidden_clearly_better
            );
        }
        let _ = writeln!(&mut out, r#","note":"{}"}}"#, json_escape(&c.note));
    }

    let _ = write!(
        &mut out,
        r#"{{"type":"verdict_summary","gate_id":"{}","experiment_id":"{}","config_hash":"{}","protocol_version":{},"overall":"{}","records_retained":{},"distinct_training_seeds":{},"distinct_dataset_seeds":{},"min_seeds_required":{},"shared_seed_warning_count":{},"warnings":["#,
        json_escape(&report.gate_id),
        json_escape(&report.experiment_id),
        json_escape(&report.config_hash),
        report.protocol_version,
        report.overall.as_str(),
        report.records_retained,
        report.distinct_training_seeds,
        report.distinct_dataset_seeds,
        report.min_seeds_required,
        report.shared_seed_warnings.len(),
    );
    for (i, w) in report.shared_seed_warnings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(&mut out, r#""{}""#, json_escape(&w.message));
    }
    out.push_str("]}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_parser_parses_sections_and_seed_ranges() {
        let src = r#"
            # Sample gate
            gate_id = sample_gate
            experiment = c2
            protocol_version = 3
            min_seeds = 5
            bootstrap_draws = 500
            alpha = 0.05
            allowed_seeds = 100..=110
            forbidden_seeds = 50..=60

            [check.gain]
            kind = paired_diff
            arm_a = local
            arm_b = baseline
            metric = accuracy
            direction = greater
            threshold = 0.02
            require_ci = true
        "#;
        let spec = GateSpec::parse(src).expect("parse gate");
        assert_eq!(spec.gate_id, "sample_gate");
        assert_eq!(spec.experiment.as_deref(), Some("c2"));
        assert_eq!(spec.min_seeds, 5);
        assert_eq!(
            spec.allowed_seeds,
            vec![SeedRange {
                start: 100,
                end: 110
            }]
        );
        assert_eq!(spec.forbidden_seeds, vec![SeedRange { start: 50, end: 60 }]);
        assert_eq!(spec.checks.len(), 1);
        assert_eq!(spec.checks[0].kind, CheckKind::PairedDiff);
        assert_eq!(spec.checks[0].direction, Direction::Greater);
    }

    #[test]
    fn paired_bootstrap_is_deterministic_from_seed() {
        let deltas = [0.05, 0.07, 0.06, 0.04, 0.08, 0.09, 0.03, 0.06];
        let seed = derive_bootstrap_seed("c2-abc123", 1, "below_baseline");
        let a = paired_bootstrap(&deltas, seed, 1000, 0.05);
        let b = paired_bootstrap(&deltas, seed, 1000, 0.05);
        assert_eq!(a, b);
        assert!(a.lower > 0.0);
        assert!(a.upper < 0.10);
    }

    #[test]
    fn student_t_interval_uses_small_sample_critical_value() {
        let values = [0.10, 0.12, 0.14, 0.11, 0.13];
        let ci = student_t_interval(&values, 0.05);
        assert_eq!(ci.df, 4);
        assert!((ci.t_crit - 2.776445).abs() < 1e-5);
        assert!(ci.lower < 0.12 && ci.upper > 0.12);
        // Must be wider than asymptotic z = 1.96 * se.
        let z_half = 1.96 * ci.se;
        assert!((ci.upper - ci.mean) > z_half);
    }

    #[test]
    fn shared_dataset_seed_warning_fires_when_all_seeds_share_one_dataset_seed() {
        let mut records = Vec::new();
        for s in 1..=5 {
            records.push(
                SeedMetricRecord::new("exp", "h1", 1, 999, s, "local")
                    .with_metric("accuracy", 0.8 + 0.01 * s as f64),
            );
            records.push(
                SeedMetricRecord::new("exp", "h1", 1, 999, s, "baseline")
                    .with_metric("accuracy", 0.6 + 0.01 * s as f64),
            );
        }
        let gate = GateSpec::parse(
            r#"
            gate_id = test_shared
            min_seeds = 5
            bootstrap_draws = 500
            [check.diff]
            kind = paired_diff
            arm_a = local
            arm_b = baseline
            metric = accuracy
            direction = greater
            threshold = 0.05
            "#,
        )
        .unwrap();
        let report = evaluate_gate(&records, &gate).unwrap();
        assert_eq!(report.overall, OverallVerdict::Pass);
        assert_eq!(report.shared_seed_warnings.len(), 1);
        assert_eq!(report.shared_seed_warnings[0].shared_dataset_seed, 999);
        assert!(report.shared_seed_warnings[0]
            .message
            .contains("SHARED_DATASET_SEED"));
    }

    #[test]
    fn pilot_status_when_seeds_below_floor() {
        let records = vec![
            SeedMetricRecord::new("exp", "h1", 1, 1, 1, "local").with_metric("accuracy", 0.9),
            SeedMetricRecord::new("exp", "h1", 1, 1, 1, "baseline").with_metric("accuracy", 0.5),
        ];
        let gate = GateSpec::parse(
            r#"
            gate_id = pilot_test
            min_seeds = 10
            bootstrap_draws = 200
            [check.diff]
            kind = paired_diff
            arm_a = local
            arm_b = baseline
            metric = accuracy
            direction = greater
            threshold = 0.0
            "#,
        )
        .unwrap();
        let report = evaluate_gate(&records, &gate).unwrap();
        assert_eq!(report.overall, OverallVerdict::Pilot);
        assert_eq!(report.checks[0].status, CheckStatus::Pilot);
    }

    #[test]
    fn hierarchical_bootstrap_check_evaluates_prediction_vectors() {
        let labels = vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
        let mut records = Vec::new();
        for s in 1..=5 {
            records.push(
                SeedMetricRecord::new("ctrl", "h-ctrl", 1, s, s, "hidden")
                    .with_metric("accuracy", 0.9)
                    .with_predictions(vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 0], labels.clone()),
            );
            records.push(
                SeedMetricRecord::new("ctrl", "h-ctrl", 1, s, s, "input_only")
                    .with_metric("accuracy", 0.5)
                    .with_predictions(vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0], labels.clone()),
            );
        }
        let gate = GateSpec::parse(
            r#"
            gate_id = hier_test
            min_seeds = 5
            bootstrap_draws = 300
            [check.hier]
            kind = hierarchical_equivalence
            arm_a = hidden
            arm_b = input_only
            direction = greater
            threshold = 0.05
            "#,
        )
        .unwrap();
        let report = evaluate_gate(&records, &gate).unwrap();
        assert_eq!(report.overall, OverallVerdict::Pass);
        let h = report.checks[0].hierarchical.expect("hierarchical summary");
        assert!(h.hidden_clearly_better);
        assert!(h.lower_95 > 0.05);
    }
}
