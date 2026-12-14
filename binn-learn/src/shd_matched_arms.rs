//! Four-arm extension of the matched SHD BPTT instrument (G4 + G5).
//!
//! Arms: `ff+fixed`, `ff+alif`, `rec+fixed`, `rec+alif`.
//!
//! # Why this is a separate module
//!
//! [`crate::shd_matched::loss_and_gradient`] is the shipped reference that
//! produced the 216 completed rust cells. Gate F requires that those cells stay
//! bit-reproducible, so that function is **not edited**. This module adds the
//! general form alongside it, and [`tests::ff_fixed_matches_shipped_reference`]
//! asserts the general path reproduces it bit-for-bit at `ff+fixed`.
//!
//! The python mirror is `scripts/shd_calibration/arms.py`, whose `selftest()`
//! already reports BIT-IDENTICAL on all seven forward/gradient arrays at
//! `ff+fixed`, and cross-checks the recurrent and adaptive backward paths
//! against an independent scalar-loop implementation at ~6e-8 relative
//! deviation. Keep the two files structurally parallel: when Gate E parity
//! fails, the diff between them is the first place to look.
//!
//! # Weight format (G4)
//!
//! `SHDWGT1` is retained unchanged as a reader and is still what `ff+fixed`
//! writes, so existing `initialization/*.weights` files keep loading
//! bit-identically. `SHDWGT2` adds the arm tag, `w_rec`, and the adaptation
//! block. Do not migrate the existing files.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::numerics::Numerics;
use crate::shd_attention::{
    attention_forward_presented, attention_gradient, attention_logits, AttentionCache,
    AttentionConfig, AttentionGradient, AttentionParams, ReadoutVariant,
};
use crate::shd_matched::{
    surrogate_derivative_scaled, MatchedAdam, MatchedForward, MatchedGradient, MatchedShdSample,
    MatchedWeights, MATCHED_PHYSICAL_TAU_MS, MATCHED_THRESHOLD, MATCHED_WEIGHTS_MAGIC,
};

/// Version 2 weight container: arm tag + recurrent block + adaptation block.
pub const MATCHED_WEIGHTS_MAGIC_V2: &[u8; 8] = b"SHDWGT2\0";
/// Version 3 weight container: everything in `SHDWGT2` plus the attention
/// read-out. **Only attention arms write it**, so `SHDWGT1` and `SHDWGT2` files
/// keep loading and rewriting byte-identically and Gate F is untouched.
pub const MATCHED_WEIGHTS_MAGIC_V3: &[u8; 8] = b"SHDWGT3\0";
/// Version 4 weight container: everything in `SHDWGT3` plus one word naming the
/// read-out variant. **Only a non-default variant writes it**, so every
/// `SHDWGT3` file keeps loading and rewriting byte-identically and Gate F is
/// untouched — the same discipline that introduced `SHDWGT3` itself.
pub const MATCHED_WEIGHTS_MAGIC_V4: &[u8; 8] = b"SHDWGT4\0";

/// Mirrors `binn-learn/src/shd_alif.rs` `DEFAULT_TAU_A` / `DEFAULT_BETA_A`.
pub const MATCHED_DEFAULT_TAU_A: f32 = 20.0;
pub const MATCHED_DEFAULT_BETA_A: f32 = 0.18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchedArm {
    pub recurrent: bool,
    pub adaptive: bool,
    /// **Axis 3**: a time-axis attention read-out on top of the rate read-out.
    /// See [`crate::shd_attention`] for what it computes and why.
    pub attention: bool,
}

impl MatchedArm {
    pub const FF_FIXED: Self = Self {
        recurrent: false,
        adaptive: false,
        attention: false,
    };
    pub const FF_ALIF: Self = Self {
        recurrent: false,
        adaptive: true,
        attention: false,
    };
    pub const REC_FIXED: Self = Self {
        recurrent: true,
        adaptive: false,
        attention: false,
    };
    pub const REC_ALIF: Self = Self {
        recurrent: true,
        adaptive: true,
        attention: false,
    };

    pub const FF_FIXED_ATTN: Self = Self {
        recurrent: false,
        adaptive: false,
        attention: true,
    };
    pub const FF_ALIF_ATTN: Self = Self {
        recurrent: false,
        adaptive: true,
        attention: true,
    };
    pub const REC_FIXED_ATTN: Self = Self {
        recurrent: true,
        adaptive: false,
        attention: true,
    };
    pub const REC_ALIF_ATTN: Self = Self {
        recurrent: true,
        adaptive: true,
        attention: true,
    };

    /// The four architecture arms registered by
    /// `PREREG_2026-08-02_SHD_BPTT_CEILING_RECALIF`. This stays four elements:
    /// every recorded cell and every pinned constant is one of these, and
    /// widening it would silently redefine what "every arm" means in tests that
    /// were written before attention existed.
    pub const ALL: [Self; 4] = [
        Self::FF_FIXED,
        Self::FF_ALIF,
        Self::REC_FIXED,
        Self::REC_ALIF,
    ];

    /// The same four with the attention read-out attached.
    pub const ALL_ATTENTION: [Self; 4] = [
        Self::FF_FIXED_ATTN,
        Self::FF_ALIF_ATTN,
        Self::REC_FIXED_ATTN,
        Self::REC_ALIF_ATTN,
    ];

    pub const fn label(self) -> &'static str {
        match (self.recurrent, self.adaptive, self.attention) {
            (false, false, false) => "ff+fixed",
            (false, true, false) => "ff+alif",
            (true, false, false) => "rec+fixed",
            (true, true, false) => "rec+alif",
            (false, false, true) => "ff+fixed+attn",
            (false, true, true) => "ff+alif+attn",
            (true, false, true) => "rec+fixed+attn",
            (true, true, true) => "rec+alif+attn",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "ff+fixed" => Ok(Self::FF_FIXED),
            "ff+alif" => Ok(Self::FF_ALIF),
            "rec+fixed" => Ok(Self::REC_FIXED),
            "rec+alif" => Ok(Self::REC_ALIF),
            "ff+fixed+attn" => Ok(Self::FF_FIXED_ATTN),
            "ff+alif+attn" => Ok(Self::FF_ALIF_ATTN),
            "rec+fixed+attn" => Ok(Self::REC_FIXED_ATTN),
            "rec+alif+attn" => Ok(Self::REC_ALIF_ATTN),
            other => Err(format!(
                "unknown arm {other:?}; expected one of ff+fixed, ff+alif, rec+fixed, \
                 rec+alif, or any of those with a +attn suffix"
            )),
        }
    }

    /// Bit 2 is the attention axis. Existing `SHDWGT2` files were written with
    /// codes 0..=3, so they load back as non-attention arms unchanged.
    const fn code(self) -> u32 {
        (self.recurrent as u32) | ((self.adaptive as u32) << 1) | ((self.attention as u32) << 2)
    }

    fn from_code(code: u32) -> Result<Self, String> {
        if code > 0b111 {
            return Err(format!("unknown arm code {code} in weight file"));
        }
        Ok(Self {
            recurrent: code & 1 != 0,
            adaptive: code & 2 != 0,
            attention: code & 4 != 0,
        })
    }
}

/// `MatchedWeights` plus the recurrent block and adaptation parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmWeights {
    pub base: MatchedWeights,
    pub arm: MatchedArm,
    /// `[hidden, hidden]`, row-major, empty for feed-forward arms.
    /// Diagonal is held at zero: a self-loop is a threshold change in disguise
    /// and would confound the adaptation axis.
    pub w_rec: Vec<f32>,
    pub tau_a: f32,
    pub beta_a: f32,
    /// Present exactly when `arm.attention`. The invariant is enforced by the
    /// constructors and re-checked on load, so a file cannot claim an attention
    /// arm and carry no attention parameters.
    pub attn: Option<AttentionParams>,
}

impl ArmWeights {
    pub fn new(base: MatchedWeights, arm: MatchedArm, w_rec: Vec<f32>) -> Result<Self, String> {
        if arm.attention {
            return Err(format!(
                "arm {} carries an attention read-out; build it with new_attentive",
                arm.label()
            ));
        }
        Self::assemble(base, arm, w_rec, None)
    }

    /// Constructor for the `+attn` arms.
    pub fn new_attentive(
        base: MatchedWeights,
        arm: MatchedArm,
        w_rec: Vec<f32>,
        attn: AttentionParams,
    ) -> Result<Self, String> {
        if !arm.attention {
            return Err(format!(
                "arm {} has no attention axis; build it with new",
                arm.label()
            ));
        }
        Self::assemble(base, arm, w_rec, Some(attn))
    }

    fn assemble(
        base: MatchedWeights,
        arm: MatchedArm,
        w_rec: Vec<f32>,
        attn: Option<AttentionParams>,
    ) -> Result<Self, String> {
        let expected = if arm.recurrent {
            base.hidden * base.hidden
        } else {
            0
        };
        if w_rec.len() != expected {
            return Err(format!(
                "arm {} expects w_rec of len {expected}, got {}",
                arm.label(),
                w_rec.len()
            ));
        }
        match (arm.attention, &attn) {
            (true, Some(params)) => params.check_shapes(base.hidden, base.n_classes)?,
            (false, None) => {}
            (true, None) => return Err(format!("arm {} needs attention params", arm.label())),
            (false, Some(_)) => {
                return Err(format!(
                    "arm {} must not carry attention params",
                    arm.label()
                ))
            }
        }
        let mut weights = Self {
            base,
            arm,
            w_rec,
            tau_a: MATCHED_DEFAULT_TAU_A,
            beta_a: MATCHED_DEFAULT_BETA_A,
            attn,
        };
        weights.enforce_zero_diagonal();
        Ok(weights)
    }

    /// Feed-forward fixed-threshold view of existing weights - no recurrent block.
    pub fn feedforward(base: MatchedWeights) -> Self {
        Self {
            base,
            arm: MatchedArm::FF_FIXED,
            w_rec: Vec::new(),
            tau_a: MATCHED_DEFAULT_TAU_A,
            beta_a: MATCHED_DEFAULT_BETA_A,
            attn: None,
        }
    }

    /// Width and depth of the attention read-out, or `None` for the four base
    /// arms. Reported into the cell record so a config change cannot be silent.
    pub fn attention_config(&self) -> Option<AttentionConfig> {
        self.attn.as_ref().map(|params| params.config)
    }

    /// Select the read-out's arithmetic. Returns whether it took effect: the
    /// four base arms have no attention block, so there is nothing to select
    /// and they compute exactly as they always did, in either mode.
    ///
    /// Refuses `Blas` in a build without Accelerate before touching anything.
    pub fn set_numerics(&mut self, numerics: Numerics) -> Result<bool, String> {
        numerics.require_available()?;
        match self.attn.as_mut() {
            Some(params) => {
                params.numerics = numerics;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    pub fn enforce_zero_diagonal(&mut self) {
        if !self.arm.recurrent {
            return;
        }
        let hidden = self.base.hidden;
        for h in 0..hidden {
            self.w_rec[h * hidden + h] = 0.0;
        }
    }

    /// `ff+fixed` writes `SHDWGT1`, byte-identical to the shipped writer, so
    /// Gate F is preserved. Non-attention arms write `SHDWGT2`, unchanged from
    /// before attention existed. Attention arms write `SHDWGT3`.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if self.arm == MatchedArm::FF_FIXED {
            return self.base.save(path);
        }
        let file = File::create(path).map_err(|error| error.to_string())?;
        let mut writer = BufWriter::new(file);
        let variant = self
            .attn
            .as_ref()
            .map_or(ReadoutVariant::DEFAULT, |params| params.config.variant);
        let magic = match (self.arm.attention, variant.is_default()) {
            (true, true) => MATCHED_WEIGHTS_MAGIC_V3,
            (true, false) => MATCHED_WEIGHTS_MAGIC_V4,
            (false, _) => MATCHED_WEIGHTS_MAGIC_V2,
        };
        writer.write_all(magic).map_err(|e| e.to_string())?;
        for value in [
            self.base.n_inputs as u32,
            self.base.hidden as u32,
            self.base.n_classes as u32,
            self.arm.code(),
        ] {
            write_u32(&mut writer, value)?;
        }
        for value in [self.tau_a, self.beta_a] {
            writer
                .write_all(&value.to_bits().to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        for &value in self
            .base
            .w_in
            .iter()
            .chain(self.base.w_out.iter())
            .chain(self.base.b_out.iter())
            .chain(self.w_rec.iter())
        {
            writer
                .write_all(&value.to_bits().to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        if let Some(params) = &self.attn {
            write_u32(&mut writer, params.config.d_model as u32)?;
            write_u32(&mut writer, params.config.layers as u32)?;
            // Appended after the shape words, and only in the V4 container, so
            // a default-variant file is byte-for-byte what it was.
            if !variant.is_default() {
                write_u32(&mut writer, variant.code())?;
            }
            for &value in params.iter_all() {
                writer
                    .write_all(&value.to_bits().to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
        }
        writer.flush().map_err(|error| error.to_string())
    }

    /// Dispatches on magic. `SHDWGT1` yields `ff+fixed` with an empty `w_rec`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut reader = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
        let mut magic = [0_u8; 8];
        reader.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic == MATCHED_WEIGHTS_MAGIC {
            drop(reader);
            return Ok(Self::feedforward(MatchedWeights::load(path)?));
        }
        let varied = &magic == MATCHED_WEIGHTS_MAGIC_V4;
        let attentive = &magic == MATCHED_WEIGHTS_MAGIC_V3 || varied;
        if &magic != MATCHED_WEIGHTS_MAGIC_V2 && !attentive {
            return Err(format!("bad matched-weight magic in {}", path.display()));
        }
        let n_inputs = read_u32(&mut reader)? as usize;
        let hidden = read_u32(&mut reader)? as usize;
        let n_classes = read_u32(&mut reader)? as usize;
        let arm = MatchedArm::from_code(read_u32(&mut reader)?)?;
        if arm.attention != attentive {
            return Err(format!(
                "{} declares arm {} but was written in the {} container",
                path.display(),
                arm.label(),
                match (attentive, varied) {
                    (true, true) => "SHDWGT4",
                    (true, false) => "SHDWGT3",
                    _ => "SHDWGT2",
                }
            ));
        }
        let tau_a = read_f32(&mut reader)?;
        let beta_a = read_f32(&mut reader)?;
        let w_in = read_f32_vec(&mut reader, n_inputs * hidden)?;
        let w_out = read_f32_vec(&mut reader, hidden * n_classes)?;
        let b_out = read_f32_vec(&mut reader, n_classes)?;
        let w_rec = read_f32_vec(&mut reader, if arm.recurrent { hidden * hidden } else { 0 })?;
        // Sized from a placeholder seed and then overwritten entry by entry in
        // the canonical `iter_all` order: the file is the authority on every
        // value, `deterministic` only allocates the blocks. `check_shapes`
        // re-asserts that afterwards.
        let attn = if attentive {
            let d_model = read_u32(&mut reader)? as usize;
            let layers = read_u32(&mut reader)? as usize;
            let variant = if varied {
                let variant = ReadoutVariant::from_code(read_u32(&mut reader)?)?;
                // A V4 file whose variant word is the default would round-trip
                // to a V3 file, so `save` could not reproduce what `load` read.
                // Refuse rather than silently rewrite it under a different
                // magic — a weight file that does not save back as itself is
                // how a reproduction gate starts lying.
                if variant.is_default() {
                    return Err(format!(
                        "{} is a SHDWGT4 container carrying the default read-out \
                         variant; that file should be SHDWGT3",
                        path.display()
                    ));
                }
                variant
            } else {
                ReadoutVariant::DEFAULT
            };
            let config = AttentionConfig::with_variant(d_model, layers, variant)?;
            let mut params = AttentionParams::deterministic(hidden, n_classes, config, 0)?;
            for value in params.iter_all_mut() {
                *value = read_f32(&mut reader)?;
            }
            params.check_shapes(hidden, n_classes)?;
            Some(params)
        } else {
            None
        };
        let mut weights = Self {
            base: MatchedWeights {
                n_inputs,
                hidden,
                n_classes,
                w_in,
                w_out,
                b_out,
            },
            arm,
            w_rec,
            tau_a,
            beta_a,
            attn,
        };
        weights.enforce_zero_diagonal();
        Ok(weights)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArmGradient {
    pub base: MatchedGradient,
    /// `[hidden, hidden]`, empty for feed-forward arms, zero diagonal.
    pub w_rec: Vec<f32>,
    /// Present exactly when the arm carries an attention read-out.
    pub attn: Option<AttentionGradient>,
}

/// Read-optimised views of the input and recurrent weights.
///
/// Construct this once for a group of samples evaluated against the same
/// weights. Training must rebuild it after every optimiser update. The values
/// are copied without arithmetic, so using the prepared path changes neither
/// the forward pass nor the gradient bit pattern.
#[derive(Clone, Debug)]
pub struct ArmWeightLayout {
    n_inputs: usize,
    hidden: usize,
    recurrent: bool,
    w_in_t: Vec<f32>,
    w_rec_t: Vec<f32>,
}

impl ArmWeightLayout {
    pub fn prepare(weights: &ArmWeights) -> Self {
        let hidden = weights.base.hidden;
        Self {
            n_inputs: weights.base.n_inputs,
            hidden,
            recurrent: weights.arm.recurrent,
            w_in_t: transpose_rows_to_columns(&weights.base.w_in, hidden, weights.base.n_inputs),
            w_rec_t: if weights.arm.recurrent {
                transpose_rows_to_columns(&weights.w_rec, hidden, hidden)
            } else {
                Vec::new()
            },
        }
    }

    fn check_compatible(&self, weights: &ArmWeights) -> Result<(), String> {
        if self.n_inputs != weights.base.n_inputs
            || self.hidden != weights.base.hidden
            || self.recurrent != weights.arm.recurrent
            || self.w_in_t.len() != weights.base.w_in.len()
            || self.w_rec_t.len() != weights.w_rec.len()
        {
            return Err("prepared weight layout/model mismatch".into());
        }
        Ok(())
    }
}

impl ArmGradient {
    pub fn zeros_like(weights: &ArmWeights) -> Self {
        Self {
            base: MatchedGradient::zeros_like(&weights.base),
            w_rec: vec![0.0; weights.w_rec.len()],
            attn: weights.attn.as_ref().map(AttentionGradient::zeros_like),
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.base.add_assign(&other.base);
        for (value, delta) in self.w_rec.iter_mut().zip(other.w_rec.iter()) {
            *value += *delta;
        }
        if let (Some(target), Some(source)) = (self.attn.as_mut(), other.attn.as_ref()) {
            target.add_assign(source);
        }
    }

    pub fn scale(&mut self, factor: f32) {
        self.base.scale(factor);
        for value in self.w_rec.iter_mut() {
            *value *= factor;
        }
        if let Some(attn) = self.attn.as_mut() {
            attn.scale(factor);
        }
    }

    pub fn l2_norm(&self) -> f32 {
        // Feed-forward arms return the shipped value untouched rather than
        // round-tripping through sqrt(x*x), which is not exact in f32. An
        // attention arm has parameters outside `base`, so it must not take this
        // path even when it is feed-forward — a norm that silently ignored a
        // whole parameter block would under-report exactly the block whose
        // stability is in question.
        if self.w_rec.is_empty() && self.attn.is_none() {
            return self.base.l2_norm();
        }
        let base = self.base.l2_norm();
        let rec: f32 = self.w_rec.iter().map(|v| v * v).sum();
        let attn: f32 = self
            .attn
            .as_ref()
            .map_or(0.0, AttentionGradient::sum_squares);
        let combined = base * base + rec + attn;
        if combined.is_finite() {
            return combined.sqrt();
        }
        // Same conditional-widening rationale as `MatchedWeights::l2_norm`, and
        // the recurrent arm is where it actually fires. Note `base * base` can
        // overflow even when `base` itself is finite, so the fallback has to
        // redo both halves in f64 rather than reusing `base`.
        let wide_base: f64 = self
            .base
            .w_in
            .iter()
            .chain(self.base.w_out.iter())
            .chain(self.base.b_out.iter())
            .map(|v| {
                let v = f64::from(*v);
                v * v
            })
            .sum();
        let wide_rec: f64 = self
            .w_rec
            .iter()
            .map(|v| {
                let v = f64::from(*v);
                v * v
            })
            .sum();
        let wide_attn: f64 = self
            .attn
            .as_ref()
            .map_or(0.0, AttentionGradient::sum_squares_wide);
        (wide_base + wide_rec + wide_attn).sqrt() as f32
    }

    pub fn all_finite(&self) -> bool {
        self.base.all_finite()
            && crate::shd_matched::all_finite_slice(&self.w_rec)
            && self.attn.as_ref().is_none_or(AttentionGradient::all_finite)
    }
}

/// General four-arm forward + BPTT backward.
///
/// At `ff+fixed` every guarded branch is skipped and the arithmetic collapses
/// term-for-term, in the same order, onto [`crate::shd_matched::loss_and_gradient`].
/// That equality is asserted bit-exactly in the tests below and is Gate F.
///
/// Reset stays **detached**, matching the shipped reference: the path
/// `du(t+1)/ds(t) = -alpha * u(t)` is deliberately not differentiated.
pub fn loss_and_gradient_arm(
    weights: &ArmWeights,
    sample: &MatchedShdSample,
) -> Result<(MatchedForward, ArmGradient), String> {
    loss_and_gradient_arm_scaled(weights, sample, 1.0)
}

/// [`loss_and_gradient_arm`] with the surrogate gain scaled.
///
/// `scale == 1.0` reproduces [`loss_and_gradient_arm`] bit-for-bit, and that is
/// the path every existing caller takes. See
/// `results/AMENDMENT_2026-08-05_SURROGATE_GAIN_FOR_RECURRENT.md`.
pub fn loss_and_gradient_arm_scaled(
    weights: &ArmWeights,
    sample: &MatchedShdSample,
    surrogate_scale: f32,
) -> Result<(MatchedForward, ArmGradient), String> {
    if sample.n_inputs != weights.base.n_inputs {
        return Err("sample/model input mismatch".into());
    }
    if sample.label as usize >= weights.base.n_classes || sample.frames.is_empty() {
        return Err("invalid label or empty framed sample".into());
    }
    let layout = ArmWeightLayout::prepare(weights);
    loss_and_gradient_arm_scaled_prepared(weights, &layout, sample, surrogate_scale)
}

/// [`loss_and_gradient_arm_scaled`] using a layout shared by many samples.
///
/// This is the batch hot path. The caller must rebuild `layout` after mutating
/// `weights`; shape compatibility is checked here, while value freshness is a
/// batch-lifetime invariant owned by the caller.
pub fn loss_and_gradient_arm_scaled_prepared(
    weights: &ArmWeights,
    layout: &ArmWeightLayout,
    sample: &MatchedShdSample,
    surrogate_scale: f32,
) -> Result<(MatchedForward, ArmGradient), String> {
    loss_and_gradient_arm_tau(
        weights,
        layout,
        sample,
        surrogate_scale,
        MATCHED_PHYSICAL_TAU_MS,
    )
}

/// [`loss_and_gradient_arm_scaled_prepared`] with the membrane time constant as
/// a parameter.
///
/// `tau_m == MATCHED_PHYSICAL_TAU_MS` — the value every other entry point
/// passes, and the 10.05 ms the campaign is calibrated at — reproduces that
/// function bit-for-bit: `alpha` is computed from the same expression on the
/// same two floats, and nothing else in the pass reads `tau_m` at all.
/// `the_default_tau_is_bit_identical_to_the_constant_path` pins that.
///
/// # Why it is an argument and not a weight-file field
///
/// `tau_a` and `beta_a` live on [`ArmWeights`] because the adaptation block is
/// part of the *model* the file describes. `tau_m` is registered per **cell**,
/// exactly as `--surrogate-scale` is
/// (`AMENDMENT_2026-08-05_SURROGATE_GAIN_FOR_RECURRENT.md`): a ladder over it
/// runs the same initialisation at several values, and putting it in the file
/// would mean a different weight file per rung and no way to pair them.
/// Reusable per-worker scratch buffers for [`loss_only_and_gradient_arm_tau_with_workspace`],
/// avoiding ~1.5 MB+ of per-sample heap allocations and deallocations across parallel batches.
#[derive(Clone, Debug, Default)]
pub struct ArmWorkspace {
    membrane: Vec<f32>,
    spikes: Vec<f32>,
    thresholds: Vec<f32>,
    previous_spike_log: Vec<f32>,
    previous_u: Vec<f32>,
    previous_s: Vec<f32>,
    adaptation: Vec<f32>,
    current: Vec<f32>,
    active_previous: Vec<usize>,
    rates: Vec<f32>,
    logits: Vec<f32>,
    direct_spike: Vec<f32>,
    du_next: Vec<f32>,
    da_next: Vec<f32>,
    du: Vec<f32>,
    da: Vec<f32>,
    grad_w_in_t: Vec<f32>,
    ds_all: Vec<f32>,
    ds_combined: Vec<f32>,
}

impl ArmWorkspace {
    #[inline]
    fn reset_zeroed(buf: &mut Vec<f32>, len: usize) {
        buf.clear();
        buf.resize(len, 0.0);
    }
}

/// Lightweight integer operation counts for a single forward pass of
/// [`forward_arm_tau_counted`].
///
/// Lives in `binn-learn` so `binn-learn` keeps its strict crate hierarchy
/// without depending on `binn-data`. Callers in `binn-lab` map these integer
/// counts into `binn_data::OpCounters`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ForwardOpCounts {
    /// Sparse accumulate (AC) operations from input/recurrent `axpy_into` and
    /// sparse spike-embedding gathers.
    pub ac_ops: u64,
    /// Dense multiply-accumulate (MAC) operations from membrane decay,
    /// threshold adaptation, rate pooling, linear readout, and attention
    /// projections.
    pub mac_ops: u64,
    /// Sparse spike routing events (active input/recurrent/embedding sources).
    pub routing_events: u64,
    /// Hidden LIF/ALIF cell state updates (`t_steps * hidden`).
    pub cell_updates: u64,
}

impl ForwardOpCounts {
    /// Saturating elementwise sum of two forward op-count records.
    #[inline]
    pub const fn saturating_add(self, other: Self) -> Self {
        Self {
            ac_ops: self.ac_ops.saturating_add(other.ac_ops),
            mac_ops: self.mac_ops.saturating_add(other.mac_ops),
            routing_events: self.routing_events.saturating_add(other.routing_events),
            cell_updates: self.cell_updates.saturating_add(other.cell_updates),
        }
    }
}

/// Forward-only evaluation and probing pass for all eight [`MatchedArm`] variants.
///
/// Computes exact bit-identical [`MatchedForward`] outputs and the optional
/// [`AttentionCache`] without allocating backward traces (`thresholds`,
/// `previous_spike_log`, `grad_w_in_t`) or executing BPTT / attention backward.
pub fn forward_arm_tau(
    weights: &ArmWeights,
    layout: &ArmWeightLayout,
    sample: &MatchedShdSample,
    tau_m: f32,
) -> Result<(MatchedForward, Option<AttentionCache>), String> {
    let (forward, attention_cache, _) = forward_arm_tau_counted(weights, layout, sample, tau_m)?;
    Ok((forward, attention_cache))
}

/// [`forward_arm_tau`] paired with exact integer [`ForwardOpCounts`].
///
/// Executes the exact same floating-point evaluation order as [`forward_arm_tau`]
/// (GC3 bit-identical) while counting sparse input/recurrent `axpy_into`
/// accumulations as AC operations and dense membrane decay, threshold
/// adaptation, linear readout, and `shd_attention` projections as MAC operations.
pub fn forward_arm_tau_counted(
    weights: &ArmWeights,
    layout: &ArmWeightLayout,
    sample: &MatchedShdSample,
    tau_m: f32,
) -> Result<(MatchedForward, Option<AttentionCache>, ForwardOpCounts), String> {
    if !(tau_m.is_finite() && tau_m > 0.0) {
        return Err(format!(
            "membrane tau must be finite and positive, got {tau_m}"
        ));
    }
    let base = &weights.base;
    let arm = weights.arm;
    if sample.n_inputs != base.n_inputs {
        return Err("sample/model input mismatch".into());
    }
    if sample.label as usize >= base.n_classes || sample.frames.is_empty() {
        return Err("invalid label or empty framed sample".into());
    }
    layout.check_compatible(weights)?;
    let t_steps = sample.frames.len();
    let hidden = base.hidden;
    let alpha = (-sample.dt_ms / tau_m).exp();
    let rho = (-1.0_f32 / weights.tau_a).exp();
    let beta_a = weights.beta_a;

    let mut membrane = vec![0.0_f32; t_steps * hidden];
    let mut spikes = vec![0.0_f32; t_steps * hidden];
    let mut previous_u = vec![0.0_f32; hidden];
    let mut previous_s = vec![0.0_f32; hidden];
    let mut adaptation = vec![0.0_f32; hidden];
    let w_in_t = &layout.w_in_t;
    let w_rec_t = &layout.w_rec_t;
    let mut current = vec![0.0_f32; hidden];
    let mut active_previous: Vec<usize> = Vec::with_capacity(hidden);
    let mut counts = ForwardOpCounts::default();
    let hidden_u64 = hidden as u64;

    for (t, frame) in sample.frames.iter().enumerate() {
        if arm.adaptive {
            for h in 0..hidden {
                adaptation[h] = rho * adaptation[h] + previous_s[h];
            }
            counts.mac_ops = counts.mac_ops.saturating_add(hidden_u64);
        }
        for h in 0..hidden {
            current[h] = alpha * previous_u[h] * (1.0 - previous_s[h]);
        }
        counts.mac_ops = counts.mac_ops.saturating_add(hidden_u64);
        counts.cell_updates = counts.cell_updates.saturating_add(hidden_u64);

        for &(channel, count) in frame {
            axpy_into(
                &mut current,
                count,
                &w_in_t[channel * hidden..(channel + 1) * hidden],
            );
            counts.ac_ops = counts.ac_ops.saturating_add(hidden_u64);
            counts.routing_events = counts.routing_events.saturating_add(1);
        }
        if arm.recurrent {
            active_previous.clear();
            for (j, &sp) in previous_s.iter().enumerate() {
                if sp != 0.0 {
                    active_previous.push(j);
                }
            }
            for &j in &active_previous {
                let spike = previous_s[j];
                axpy_into(&mut current, spike, &w_rec_t[j * hidden..(j + 1) * hidden]);
                counts.ac_ops = counts.ac_ops.saturating_add(hidden_u64);
                counts.routing_events = counts.routing_events.saturating_add(1);
            }
        }
        let mem_t = &mut membrane[t * hidden..(t + 1) * hidden];
        let spk_t = &mut spikes[t * hidden..(t + 1) * hidden];
        if arm.adaptive {
            for h in 0..hidden {
                let threshold = MATCHED_THRESHOLD + beta_a * adaptation[h];
                let spike = f32::from(current[h] >= threshold);
                mem_t[h] = current[h];
                spk_t[h] = spike;
                previous_u[h] = current[h];
                previous_s[h] = spike;
            }
            counts.mac_ops = counts.mac_ops.saturating_add(hidden_u64);
        } else {
            for h in 0..hidden {
                let spike = f32::from(current[h] >= MATCHED_THRESHOLD);
                mem_t[h] = current[h];
                spk_t[h] = spike;
                previous_u[h] = current[h];
                previous_s[h] = spike;
            }
        }
    }

    let inv_t = 1.0 / t_steps as f32;
    let mut rates = vec![0.0_f32; hidden];
    for t in 0..t_steps {
        axpy_into(&mut rates, inv_t, &spikes[t * hidden..(t + 1) * hidden]);
    }
    counts.mac_ops = counts
        .mac_ops
        .saturating_add((t_steps as u64).saturating_mul(hidden_u64));

    let attention_cache = match &weights.attn {
        Some(params) => {
            let cache = attention_forward_presented(
                params,
                &spikes,
                t_steps,
                sample.hidden_time_permutation.as_deref(),
            )?;
            let d = params.config.d_model as u64;
            let t_u64 = t_steps as u64;
            let layers = params.blocks.len() as u64;
            // Sparse spike-gather embedding `W_e` (active spikes × d_model).
            let active_spikes = spikes.iter().filter(|&&sp| sp != 0.0).count() as u64;
            counts.ac_ops = counts
                .ac_ops
                .saturating_add(active_spikes.saturating_mul(d));
            counts.routing_events = counts.routing_events.saturating_add(active_spikes);
            // Per-layer dense projections: Q, K, V (3*T*d*d), QK^T (T*T*d),
            // A*V (T*T*d), W_o (T*d*d), plus optional QK-norm (2*T*d).
            let qkv_o = 4u64
                .saturating_mul(t_u64)
                .saturating_mul(d)
                .saturating_mul(d);
            let attn_scores_ctx = 2u64
                .saturating_mul(t_u64)
                .saturating_mul(t_u64)
                .saturating_mul(d);
            let qk_norm_ops = if params.config.variant.qk_norm {
                2u64.saturating_mul(t_u64).saturating_mul(d)
            } else {
                0
            };
            let per_layer_macs = qkv_o
                .saturating_add(attn_scores_ctx)
                .saturating_add(qk_norm_ops);
            counts.mac_ops = counts
                .mac_ops
                .saturating_add(layers.saturating_mul(per_layer_macs));
            Some(cache)
        }
        None => None,
    };

    let mut logits = base.b_out.clone();
    for (class, logit) in logits.iter_mut().enumerate() {
        let row = class * hidden;
        for (h, rate) in rates.iter().enumerate() {
            *logit += base.w_out[row + h] * rate;
        }
    }
    counts.mac_ops = counts
        .mac_ops
        .saturating_add((base.n_classes as u64).saturating_mul(hidden_u64));

    if let (Some(params), Some(cache)) = (&weights.attn, &attention_cache) {
        for (logit, delta) in logits
            .iter_mut()
            .zip(attention_logits(params, cache.pooled()))
        {
            *logit += delta;
        }
        counts.mac_ops = counts
            .mac_ops
            .saturating_add((base.n_classes as u64).saturating_mul(params.config.d_model as u64));
    }
    let prediction = argmax(&logits);
    let probabilities = softmax(&logits);
    let loss = -probabilities[sample.label as usize].max(1e-30).ln();

    Ok((
        MatchedForward {
            membrane,
            spikes,
            rates,
            logits,
            loss,
            prediction,
        },
        attention_cache,
        counts,
    ))
}

/// [`loss_and_gradient_arm_tau`] reusing `workspace` and returning `(loss, gradient)`
/// without materialising per-sample `MatchedForward` vectors for training batches.
pub fn loss_only_and_gradient_arm_tau_with_workspace(
    weights: &ArmWeights,
    layout: &ArmWeightLayout,
    sample: &MatchedShdSample,
    surrogate_scale: f32,
    tau_m: f32,
    workspace: &mut ArmWorkspace,
) -> Result<(f32, ArmGradient), String> {
    let (loss, _prediction, gradient) = run_loss_and_gradient_with_workspace(
        weights,
        layout,
        sample,
        surrogate_scale,
        tau_m,
        workspace,
    )?;
    Ok((loss, gradient))
}

pub fn loss_and_gradient_arm_tau(
    weights: &ArmWeights,
    layout: &ArmWeightLayout,
    sample: &MatchedShdSample,
    surrogate_scale: f32,
    tau_m: f32,
) -> Result<(MatchedForward, ArmGradient), String> {
    let mut workspace = ArmWorkspace::default();
    let (loss, prediction, gradient) = run_loss_and_gradient_with_workspace(
        weights,
        layout,
        sample,
        surrogate_scale,
        tau_m,
        &mut workspace,
    )?;
    Ok((
        MatchedForward {
            membrane: std::mem::take(&mut workspace.membrane),
            spikes: std::mem::take(&mut workspace.spikes),
            rates: std::mem::take(&mut workspace.rates),
            logits: std::mem::take(&mut workspace.logits),
            loss,
            prediction,
        },
        gradient,
    ))
}

fn run_loss_and_gradient_with_workspace(
    weights: &ArmWeights,
    layout: &ArmWeightLayout,
    sample: &MatchedShdSample,
    surrogate_scale: f32,
    tau_m: f32,
    workspace: &mut ArmWorkspace,
) -> Result<(f32, usize, ArmGradient), String> {
    if !(tau_m.is_finite() && tau_m > 0.0) {
        return Err(format!(
            "membrane tau must be finite and positive, got {tau_m}"
        ));
    }
    let base = &weights.base;
    let arm = weights.arm;
    if sample.n_inputs != base.n_inputs {
        return Err("sample/model input mismatch".into());
    }
    if sample.label as usize >= base.n_classes || sample.frames.is_empty() {
        return Err("invalid label or empty framed sample".into());
    }
    layout.check_compatible(weights)?;
    let t_steps = sample.frames.len();
    let hidden = base.hidden;
    let alpha = (-sample.dt_ms / tau_m).exp();
    let rho = (-1.0_f32 / weights.tau_a).exp();
    let beta_a = weights.beta_a;

    ArmWorkspace::reset_zeroed(&mut workspace.membrane, t_steps * hidden);
    ArmWorkspace::reset_zeroed(&mut workspace.spikes, t_steps * hidden);
    // Both of these are `t_steps * hidden` — 1 MB each at the anchor — and both
    // are dead for `ff+fixed`: `thresholds` is the constant `MATCHED_THRESHOLD`
    // unless the arm adapts, and `previous_spike_log` is only ever read by the
    // recurrent backward.
    if arm.adaptive {
        workspace.thresholds.clear();
        workspace
            .thresholds
            .resize(t_steps * hidden, MATCHED_THRESHOLD);
    } else {
        workspace.thresholds.clear();
    }
    if arm.recurrent {
        ArmWorkspace::reset_zeroed(&mut workspace.previous_spike_log, t_steps * hidden);
    } else {
        workspace.previous_spike_log.clear();
    }
    ArmWorkspace::reset_zeroed(&mut workspace.previous_u, hidden);
    ArmWorkspace::reset_zeroed(&mut workspace.previous_s, hidden);
    ArmWorkspace::reset_zeroed(&mut workspace.adaptation, hidden);
    ArmWorkspace::reset_zeroed(&mut workspace.current, hidden);
    workspace.active_previous.clear();
    workspace.active_previous.reserve(hidden);

    // Slices, not `&mut Vec<f32>`. Through a `&mut Vec` every `buf[h]` re-reads
    // the Vec's pointer and length from the workspace, and LLVM cannot prove
    // the element store leaves those header words alone - so the two hot
    // loops below kept one bounds-checked element per iteration and were never
    // vectorised (profile: ~90% of a base cell's CPU). A slice is the pointer
    // and length in registers, and `zip` in `axpy_into` drops the checks.
    let membrane = &mut workspace.membrane[..];
    let spikes = &mut workspace.spikes[..];
    let thresholds = &mut workspace.thresholds[..];
    let previous_spike_log = &mut workspace.previous_spike_log[..];
    let previous_u = &mut workspace.previous_u[..];
    let previous_s = &mut workspace.previous_s[..];
    let adaptation = &mut workspace.adaptation[..];
    let current = &mut workspace.current[..];
    let active_previous = &mut workspace.active_previous;

    let w_in_t = &layout.w_in_t;
    let w_rec_t = &layout.w_rec_t;

    for (t, frame) in sample.frames.iter().enumerate() {
        if arm.recurrent {
            previous_spike_log[t * hidden..(t + 1) * hidden].copy_from_slice(previous_s);
        }
        if arm.adaptive {
            for h in 0..hidden {
                adaptation[h] = rho * adaptation[h] + previous_s[h];
            }
        }
        for h in 0..hidden {
            current[h] = alpha * previous_u[h] * (1.0 - previous_s[h]);
        }
        for &(channel, count) in frame {
            axpy_into(
                current,
                count,
                &w_in_t[channel * hidden..(channel + 1) * hidden],
            );
        }
        if arm.recurrent {
            // The drive must read the previous timestep's spikes, which is
            // what the `previous_spike_log` snapshot taken above holds.
            //
            // See `DEFECT_2026-08-03_RECURRENT_ARM_FORWARD_BACKWARD_MISMATCH.md`.
            active_previous.clear();
            let prev_t = &previous_spike_log[t * hidden..(t + 1) * hidden];
            for (j, &sp) in prev_t.iter().enumerate() {
                if sp != 0.0 {
                    active_previous.push(j);
                }
            }
            for &j in active_previous.iter() {
                let spike = prev_t[j];
                axpy_into(current, spike, &w_rec_t[j * hidden..(j + 1) * hidden]);
            }
        }
        let mem_t = &mut membrane[t * hidden..(t + 1) * hidden];
        let spk_t = &mut spikes[t * hidden..(t + 1) * hidden];
        if arm.adaptive {
            let thr_t = &mut thresholds[t * hidden..(t + 1) * hidden];
            for h in 0..hidden {
                let threshold = MATCHED_THRESHOLD + beta_a * adaptation[h];
                let spike = f32::from(current[h] >= threshold);
                mem_t[h] = current[h];
                spk_t[h] = spike;
                thr_t[h] = threshold;
                previous_u[h] = current[h];
                previous_s[h] = spike;
            }
        } else {
            for h in 0..hidden {
                let spike = f32::from(current[h] >= MATCHED_THRESHOLD);
                mem_t[h] = current[h];
                spk_t[h] = spike;
                previous_u[h] = current[h];
                previous_s[h] = spike;
            }
        }
    }

    let inv_t = 1.0 / t_steps as f32;
    ArmWorkspace::reset_zeroed(&mut workspace.rates, hidden);
    let rates = &mut workspace.rates[..];
    for t in 0..t_steps {
        axpy_into(rates, inv_t, &spikes[t * hidden..(t + 1) * hidden]);
    }
    let attention_cache = match &weights.attn {
        Some(params) => Some(attention_forward_presented(
            params,
            spikes,
            t_steps,
            sample.hidden_time_permutation.as_deref(),
        )?),
        None => None,
    };

    workspace.logits.clear();
    workspace.logits.extend_from_slice(&base.b_out);
    let logits = &mut workspace.logits;
    for (class, logit) in logits.iter_mut().enumerate() {
        let row = class * hidden;
        for (h, rate) in rates.iter().enumerate() {
            *logit += base.w_out[row + h] * rate;
        }
    }
    if let (Some(params), Some(cache)) = (&weights.attn, &attention_cache) {
        for (logit, delta) in logits
            .iter_mut()
            .zip(attention_logits(params, cache.pooled()))
        {
            *logit += delta;
        }
    }
    let prediction = argmax(logits);
    let mut probabilities = softmax(logits);
    let loss = -probabilities[sample.label as usize].max(1e-30).ln();
    probabilities[sample.label as usize] -= 1.0;

    let mut gradient = ArmGradient::zeros_like(weights);
    gradient.base.b_out.copy_from_slice(&probabilities);
    let ds_attn = match (&weights.attn, &attention_cache) {
        (Some(params), Some(cache)) => {
            let (attention, ds_attn) = attention_gradient(params, cache, spikes, &probabilities)?;
            gradient.attn = Some(attention);
            ds_attn
        }
        _ => Vec::new(),
    };
    ArmWorkspace::reset_zeroed(&mut workspace.direct_spike, hidden);
    let direct_spike = &mut workspace.direct_spike;
    for (class, probability) in probabilities.iter().copied().enumerate() {
        let row = class * hidden;
        for h in 0..hidden {
            gradient.base.w_out[row + h] = probability * rates[h];
            direct_spike[h] += base.w_out[row + h] * probability * inv_t;
        }
    }

    ArmWorkspace::reset_zeroed(&mut workspace.du_next, hidden);
    ArmWorkspace::reset_zeroed(&mut workspace.da_next, hidden);
    ArmWorkspace::reset_zeroed(&mut workspace.du, hidden);
    ArmWorkspace::reset_zeroed(&mut workspace.da, hidden);
    ArmWorkspace::reset_zeroed(&mut workspace.grad_w_in_t, base.n_inputs * hidden);
    ArmWorkspace::reset_zeroed(&mut workspace.ds_all, hidden);
    if arm.attention {
        ArmWorkspace::reset_zeroed(&mut workspace.ds_combined, hidden);
    } else {
        workspace.ds_combined.clear();
    }

    let mut du_next = &mut workspace.du_next[..];
    let mut da_next = &mut workspace.da_next[..];
    let mut du = &mut workspace.du[..];
    let mut da = &mut workspace.da[..];
    let grad_w_in_t = &mut workspace.grad_w_in_t[..];
    let ds_all = &mut workspace.ds_all[..];
    let ds_combined = &mut workspace.ds_combined[..];

    for t in (0..t_steps).rev() {
        let frame = &sample.frames[t];
        if arm.recurrent {
            ds_all.copy_from_slice(direct_spike);
            #[allow(clippy::needless_range_loop)]
            for j in 0..hidden {
                let backward_drive = du_next[j];
                let row = &weights.w_rec[j * hidden..(j + 1) * hidden];
                for h in 0..hidden {
                    ds_all[h] += backward_drive * row[h];
                }
            }
        }
        let base_ds: &[f32] = if arm.recurrent { ds_all } else { direct_spike };
        let ds_source: &[f32] = if arm.attention {
            let ds_attn_t = &ds_attn[t * hidden..(t + 1) * hidden];
            for h in 0..hidden {
                ds_combined[h] = base_ds[h] + ds_attn_t[h];
            }
            ds_combined
        } else {
            base_ds
        };
        let mem_t = &membrane[t * hidden..(t + 1) * hidden];
        let spk_t = &spikes[t * hidden..(t + 1) * hidden];
        if arm.adaptive {
            let thr_t = &thresholds[t * hidden..(t + 1) * hidden];
            for h in 0..hidden {
                let ds = ds_source[h] + da_next[h];
                let gated = ds * surrogate_derivative_scaled(mem_t[h] - thr_t[h], surrogate_scale);
                du[h] = gated + alpha * (1.0 - spk_t[h]) * du_next[h];
                da[h] = -beta_a * gated + rho * da_next[h];
            }
        } else {
            for h in 0..hidden {
                let ds = ds_source[h];
                let gated =
                    ds * surrogate_derivative_scaled(mem_t[h] - MATCHED_THRESHOLD, surrogate_scale);
                du[h] = gated + alpha * (1.0 - spk_t[h]) * du_next[h];
            }
        }
        for &(channel, count) in frame {
            axpy_into(
                &mut grad_w_in_t[channel * hidden..(channel + 1) * hidden],
                count,
                du,
            );
        }
        if arm.recurrent {
            active_previous.clear();
            let prev_t = &previous_spike_log[t * hidden..(t + 1) * hidden];
            for (j, &sp) in prev_t.iter().enumerate() {
                if sp != 0.0 {
                    active_previous.push(j);
                }
            }
            #[allow(clippy::needless_range_loop)]
            for h in 0..hidden {
                let rec_row = h * hidden;
                let unit_drive = du[h];
                for &j in active_previous.iter() {
                    gradient.w_rec[rec_row + j] += unit_drive * prev_t[j];
                }
            }
        }
        // `du` is rewritten in full at the top of the next iteration, so the
        // copy `du_next = du` is a pointer swap: `du_next` now holds this
        // step's values and `du` is scratch.
        std::mem::swap(&mut du, &mut du_next);
        if arm.adaptive {
            std::mem::swap(&mut da, &mut da_next);
        }
    }

    // Fold back to `[hidden, n_inputs]` so `add_assign`, `l2_norm`, and Adam
    // see byte-for-byte what they saw before this optimisation.
    transpose_blocked(grad_w_in_t, base.n_inputs, hidden, &mut gradient.base.w_in);

    if arm.recurrent {
        for h in 0..hidden {
            gradient.w_rec[h * hidden + h] = 0.0;
        }
    }

    Ok((loss, prediction, gradient))
}

/// `dst[i] = dst[i] + src[i] * scale`: one multiply, then one add, per element.
///
/// Elementwise, so it has no reduction order to disturb, and written as a
/// `zip` over two slices so LLVM sees `dst` and `src` as disjoint and emits
/// `fmul.4s` + `fadd.4s` - never a fused `fmla`, which would round once instead
/// of twice and move every recorded cell. `src[i] * scale` and `scale *
/// src[i]` are the same IEEE product, so call sites may pass either spelling.
/// `scalar_oracle_for_axpy_into` in the tests pins the equivalence.
#[inline]
fn axpy_into(dst: &mut [f32], scale: f32, src: &[f32]) {
    for (target, &item) in dst.iter_mut().zip(src) {
        *target += item * scale;
    }
}

/// `[rows, cols]` row-major to `[cols, rows]` row-major.
///
/// Used to pivot `w_in` for the input-drive loop. Pure data movement — no
/// arithmetic, so it cannot perturb any float result.
fn transpose_rows_to_columns(source: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut transposed = vec![0.0_f32; rows * cols];
    transpose_blocked(source, rows, cols, &mut transposed);
    transposed
}

/// Side of the square tile [`transpose_blocked`] moves at a time: sixteen `f32`
/// is one 64-byte line, so a tile reads and writes whole lines.
const TRANSPOSE_TILE: usize = 16;

/// `dst[col * rows + row] = src[row * cols + col]` for every cell.
///
/// Pure data movement, so it cannot perturb a float. The naive order strides a
/// whole row on one side for every element - one cache line per element, 358k
/// of them per sample at h512 - where a 16x16 tile touches each of its 32 lines
/// sixteen times while they are still resident.
fn transpose_blocked(src: &[f32], rows: usize, cols: usize, dst: &mut [f32]) {
    assert_eq!(src.len(), rows * cols, "src must be [rows, cols]");
    assert_eq!(dst.len(), rows * cols, "dst must be [cols, rows]");
    for row0 in (0..rows).step_by(TRANSPOSE_TILE) {
        let row1 = (row0 + TRANSPOSE_TILE).min(rows);
        // The part of this tile that is a whole number of 4x4 blocks goes
        // through `transpose_4x4`; the ragged right and bottom edges are moved
        // one cell at a time.
        let row4 = row0 + (row1 - row0) / 4 * 4;
        for col0 in (0..cols).step_by(TRANSPOSE_TILE) {
            let col1 = (col0 + TRANSPOSE_TILE).min(cols);
            let col4 = col0 + (col1 - col0) / 4 * 4;
            for row in (row0..row4).step_by(4) {
                for col in (col0..col4).step_by(4) {
                    // Both slices start at the block's top-left cell and reach
                    // at least its bottom-right one, because `row + 3 < rows`
                    // and `col + 3 < cols`.
                    transpose_4x4(
                        &src[row * cols + col..],
                        cols,
                        &mut dst[col * rows + row..],
                        rows,
                    );
                }
                for col in col4..col1 {
                    for r in row..row + 4 {
                        dst[col * rows + r] = src[r * cols + col];
                    }
                }
            }
            for row in row4..row1 {
                for col in col0..col1 {
                    dst[col * rows + row] = src[row * cols + col];
                }
            }
        }
    }
}

/// Move one 4x4 block: `dst[c * dst_stride + r] = src[r * src_stride + c]` for
/// `r, c` in `0..4`. Both slices must reach the block's last cell.
fn transpose_4x4(src: &[f32], src_stride: usize, dst: &mut [f32], dst_stride: usize) {
    assert!(src.len() > 3 * src_stride + 3, "src must reach the block");
    assert!(dst.len() > 3 * dst_stride + 3, "dst must reach the block");
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is a baseline feature of every aarch64 target, so the `neon` target feature this call requires is always present; the asserts above guarantee every 16-byte read of `src` and write of `dst` made by the callee is in bounds.
        unsafe {
            neon_transpose::block_4x4(src.as_ptr(), src_stride, dst.as_mut_ptr(), dst_stride)
        };
    }
    #[cfg(not(target_arch = "aarch64"))]
    for row in 0..4 {
        for col in 0..4 {
            dst[col * dst_stride + row] = src[row * src_stride + col];
        }
    }
}

/// The classic 4x4 transpose from two rounds of `trn`: pure lane shuffles, no
/// arithmetic, so every bit pattern (signed zeros, NaN payloads) is preserved.
#[cfg(target_arch = "aarch64")]
mod neon_transpose {
    use std::arch::aarch64::{
        vld1q_f32, vreinterpretq_f32_f64, vreinterpretq_f64_f32, vst1q_f32, vtrn1q_f32, vtrn1q_f64,
        vtrn2q_f32, vtrn2q_f64,
    };

    /// Reads rows `0..4` of four floats from `src` (`src_stride` floats apart)
    /// and writes them as columns to `dst` (`dst_stride` floats apart).
    ///
    /// # Safety
    ///
    /// `src` must be valid for reads of `3 * src_stride + 4` floats and `dst`
    /// valid for writes of `3 * dst_stride + 4` floats. Alignment is f32 only:
    /// `vld1q_f32`/`vst1q_f32` accept any f32-aligned address.
    #[target_feature(enable = "neon")]
    // SAFETY: invariant - the caller upholds the `# Safety` contract above; this function performs only the loads and stores that contract covers.
    pub(super) unsafe fn block_4x4(
        src: *const f32,
        src_stride: usize,
        dst: *mut f32,
        dst_stride: usize,
    ) {
        // SAFETY: each of the four loads reads 4 floats starting `k * src_stride` floats in for k in 0..4, all inside the `3 * src_stride + 4` floats the contract makes readable.
        let (a, b, c, d) = unsafe {
            (
                vld1q_f32(src),
                vld1q_f32(src.add(src_stride)),
                vld1q_f32(src.add(2 * src_stride)),
                vld1q_f32(src.add(3 * src_stride)),
            )
        };
        let ab_even = vtrn1q_f32(a, b);
        let ab_odd = vtrn2q_f32(a, b);
        let cd_even = vtrn1q_f32(c, d);
        let cd_odd = vtrn2q_f32(c, d);
        let wide = vreinterpretq_f64_f32;
        let narrow = vreinterpretq_f32_f64;
        let out0 = narrow(vtrn1q_f64(wide(ab_even), wide(cd_even)));
        let out1 = narrow(vtrn1q_f64(wide(ab_odd), wide(cd_odd)));
        let out2 = narrow(vtrn2q_f64(wide(ab_even), wide(cd_even)));
        let out3 = narrow(vtrn2q_f64(wide(ab_odd), wide(cd_odd)));
        // SAFETY: each of the four stores writes 4 floats starting `k * dst_stride` floats in for k in 0..4, all inside the `3 * dst_stride + 4` floats the contract makes writable.
        unsafe {
            vst1q_f32(dst, out0);
            vst1q_f32(dst.add(dst_stride), out1);
            vst1q_f32(dst.add(2 * dst_stride), out2);
            vst1q_f32(dst.add(3 * dst_stride), out3);
        }
    }
}

/// Adam over the base parameters plus the recurrent block.
///
/// At `ff+fixed` this delegates entirely to [`MatchedAdam`] and returns its
/// value unchanged, so the shipped optimiser path is bit-preserved (Gate F).
#[derive(Clone, Debug)]
pub struct ArmAdam {
    base: MatchedAdam,
    m_rec: Vec<f32>,
    v_rec: Vec<f32>,
    m_attn: Vec<f32>,
    v_attn: Vec<f32>,
    step: usize,
    base_parameter_count: usize,
}

impl ArmAdam {
    pub fn new(weights: &ArmWeights) -> Self {
        let attention_parameters = weights
            .attn
            .as_ref()
            .map_or(0, AttentionParams::parameter_count);
        Self {
            base: MatchedAdam::new(&weights.base),
            m_rec: vec![0.0; weights.w_rec.len()],
            v_rec: vec![0.0; weights.w_rec.len()],
            m_attn: vec![0.0; attention_parameters],
            v_attn: vec![0.0; attention_parameters],
            step: 0,
            base_parameter_count: weights.base.w_in.len()
                + weights.base.w_out.len()
                + weights.base.b_out.len(),
        }
    }

    /// Returns the RMS update magnitude across every parameter, matching the
    /// shipped definition. For recurrent arms the base contribution is
    /// recovered as `rms^2 * n_base`; that recovery is exact to f64 rounding
    /// and only feeds the `mean_update_rms` diagnostic, never a parity gate.
    pub fn update(
        &mut self,
        weights: &mut ArmWeights,
        gradient: &ArmGradient,
        lr: f32,
        weight_decay: f32,
    ) -> f32 {
        self.step += 1;
        let base_rms = self
            .base
            .update(&mut weights.base, &gradient.base, lr, weight_decay);
        if !weights.arm.recurrent && !weights.arm.attention {
            return base_rms;
        }
        let correction1 = 1.0 - crate::shd_matched::MATCHED_ADAM_BETA1.powi(self.step as i32);
        let correction2 = 1.0 - crate::shd_matched::MATCHED_ADAM_BETA2.powi(self.step as i32);
        let mut squared_step =
            f64::from(base_rms) * f64::from(base_rms) * self.base_parameter_count as f64;
        let mut n_step = self.base_parameter_count;
        // Coupled L2, same arithmetic as `MatchedAdam::update_slice`
        // (`gradient + weight_decay * weight` before the moments). Not
        // byte-identical with that function, so it is not merged.
        for index in 0..weights.w_rec.len() {
            let gradient_value = gradient.w_rec[index] + weight_decay * weights.w_rec[index];
            self.m_rec[index] = crate::shd_matched::MATCHED_ADAM_BETA1 * self.m_rec[index]
                + (1.0 - crate::shd_matched::MATCHED_ADAM_BETA1) * gradient_value;
            self.v_rec[index] = crate::shd_matched::MATCHED_ADAM_BETA2 * self.v_rec[index]
                + (1.0 - crate::shd_matched::MATCHED_ADAM_BETA2) * gradient_value * gradient_value;
            let update = lr * (self.m_rec[index] / correction1)
                / ((self.v_rec[index] / correction2).sqrt() + crate::shd_matched::MATCHED_ADAM_EPS);
            weights.w_rec[index] -= update;
            squared_step += f64::from(update) * f64::from(update);
            n_step += 1;
        }
        // Attention parameters take the same coupled L2 rule as the recurrent
        // loop and as `MatchedAdam::update_slice`
        // (`entry + weight_decay * parameter` before the moments). The earlier
        // comment called this decoupled; the arithmetic is coupled L2, not
        // AdamW. Not byte-identical with either copy, so it stays separate.
        // Walked in the canonical `iter_all` order so the moment buffers stay
        // aligned with the parameters across save and load.
        if let (Some(params), Some(attention)) = (weights.attn.as_mut(), gradient.attn.as_ref()) {
            for (index, (parameter, entry)) in
                params.iter_all_mut().zip(attention.iter_all()).enumerate()
            {
                let gradient_value = *entry + weight_decay * *parameter;
                self.m_attn[index] = crate::shd_matched::MATCHED_ADAM_BETA1 * self.m_attn[index]
                    + (1.0 - crate::shd_matched::MATCHED_ADAM_BETA1) * gradient_value;
                self.v_attn[index] = crate::shd_matched::MATCHED_ADAM_BETA2 * self.v_attn[index]
                    + (1.0 - crate::shd_matched::MATCHED_ADAM_BETA2)
                        * gradient_value
                        * gradient_value;
                let update = lr * (self.m_attn[index] / correction1)
                    / ((self.v_attn[index] / correction2).sqrt()
                        + crate::shd_matched::MATCHED_ADAM_EPS);
                *parameter -= update;
                squared_step += f64::from(update) * f64::from(update);
                n_step += 1;
            }
        }
        weights.enforce_zero_diagonal();
        (squared_step / n_step.max(1) as f64).sqrt() as f32
    }
}

// ---------------------------------------------------------------------------
// local helpers (kept private; the shipped module's copies are not public)
// ---------------------------------------------------------------------------

/// Byte-for-byte the shipped [`crate::shd_matched`] rule, and it must stay that
/// way.
///
/// This previously used a strict `>` scan, which keeps the **first** maximum,
/// while the shipped path uses `max_by(total_cmp)`, which keeps the **last**.
/// The two disagree wherever the maximum is not unique:
///
/// | logits | shipped | old scan |
/// |---|---|---|
/// | `[0, 0, 0, 0]` — a silent network | 3 | 0 |
/// | `[1, 3, 3, 2]` — tie at the maximum | 2 | 1 |
/// | `[-0.0, 0.0]` | 1 | 0 |
/// | `[1, NaN, 3]` | 1 | 2 |
///
/// `prediction` feeds `accuracy`, `majority_prediction` and
/// `classes_predicted` — three fields Gate F compares against the 216 recorded
/// cells, which were produced by the shipped path. The instrument now runs this
/// path, so a single tied sample would have silently changed a recorded result.
/// Gate F passed only because no tie happened to occur in the 13 regressed
/// cells; that is luck, not a guarantee, and all-equal logits are exactly what
/// a collapsed network produces — a failure mode `silent_fraction` exists to
/// track.
///
/// `total_cmp` is also a total order, so NaN is ranked deterministically rather
/// than being skipped by comparisons that are false by definition.
fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map_or(0, |(index, _)| index)
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut values: Vec<f32> = logits.iter().map(|v| (v - maximum).exp()).collect();
    let total: f32 = values.iter().sum();
    for value in values.iter_mut() {
        *value /= total;
    }
    values
}

fn write_u32<W: Write>(writer: &mut W, value: u32) -> Result<(), String> {
    writer
        .write_all(&value.to_le_bytes())
        .map_err(|error| error.to_string())
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32, String> {
    let mut buffer = [0_u8; 4];
    reader
        .read_exact(&mut buffer)
        .map_err(|error| error.to_string())?;
    Ok(u32::from_le_bytes(buffer))
}

fn read_f32<R: Read>(reader: &mut R) -> Result<f32, String> {
    Ok(f32::from_bits(read_u32(reader)?))
}

fn read_f32_vec<R: Read>(reader: &mut R, count: usize) -> Result<Vec<f32>, String> {
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        values.push(read_f32(reader)?);
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shd_matched::loss_and_gradient as shipped_loss_and_gradient;

    fn sample() -> MatchedShdSample {
        let mut frames = Vec::new();
        for t in 0..30 {
            let mut frame = Vec::new();
            for k in 0..6 {
                frame.push((((t * 7 + k * 11) % 40) as usize, 1.0_f32));
            }
            frames.push(frame);
        }
        MatchedShdSample {
            label: 7,
            frames,
            n_inputs: 40,
            dt_ms: 10.0,
            hidden_time_permutation: None,
        }
    }

    fn arm_weights(arm: MatchedArm, seed: u64) -> ArmWeights {
        let base = MatchedWeights::deterministic(40, 24, 20, seed);
        let hidden = base.hidden;
        let w_rec = if arm.recurrent {
            (0..hidden * hidden)
                .map(|i| (((i % 17) as f32) - 8.0) * 2e-2)
                .collect()
        } else {
            Vec::new()
        };
        ArmWeights::new(base, arm, w_rec).unwrap()
    }

    /// Central-difference derivative of the loss w.r.t. one parameter.
    fn numerical_gradient(
        weights: &ArmWeights,
        sample: &MatchedShdSample,
        select: impl Fn(&mut ArmWeights) -> &mut f32,
        epsilon: f32,
    ) -> f32 {
        let mut plus = weights.clone();
        *select(&mut plus) += epsilon;
        let mut minus = weights.clone();
        *select(&mut minus) -= epsilon;
        let plus_loss = loss_and_gradient_arm(&plus, sample).unwrap().0.loss;
        let minus_loss = loss_and_gradient_arm(&minus, sample).unwrap().0.loss;
        (plus_loss - minus_loss) / (2.0 * epsilon)
    }

    /// Finite-difference check of the readout gradient, for all four arms.
    ///
    /// **Only `w_out` and `b_out` can be checked this way, and that is a fact
    /// about the model, not a shortcut.** The spike function is a hard
    /// threshold, so the loss is piecewise constant in `w_in` and `w_rec`: the
    /// true derivative is 0 almost everywhere and undefined on the flip set.
    /// The analytic values this module produces for those blocks are
    /// *surrogate* gradients, deliberately not the true gradient. Finite
    /// differencing them returns exactly 0.0 and proves nothing — an early
    /// version of this test asserted otherwise and failed for that reason.
    ///
    /// The readout is different: given the spike train, the loss is smooth in
    /// `w_out`/`b_out`, so the gradient there is exact and checkable. This
    /// generalises `shd_matched::tests::readout_gradient_matches_finite_difference`
    /// from the shipped `ff+fixed` path to all four arms.
    ///
    /// The consequence for the recurrent defect is worth stating plainly: no
    /// gradient check can catch a wrong-timestep recurrent forward, because the
    /// gradient that would expose it is unavailable in principle. That is why
    /// the forward has to be pinned directly, which is the next test.
    #[test]
    fn readout_gradient_matches_finite_difference_for_every_arm() {
        let sample = sample();
        for arm in MatchedArm::ALL {
            let weights = arm_weights(arm, 91);
            let (_, gradient) = loss_and_gradient_arm(&weights, &sample).unwrap();

            let mut checks: Vec<(&str, usize, f32, f32)> = Vec::new();
            for &index in &[0_usize, 41, 233] {
                checks.push((
                    "w_out",
                    index,
                    gradient.base.w_out[index],
                    numerical_gradient(&weights, &sample, |w| &mut w.base.w_out[index], 1e-3),
                ));
            }
            for &index in &[0_usize, 7] {
                checks.push((
                    "b_out",
                    index,
                    gradient.base.b_out[index],
                    numerical_gradient(&weights, &sample, |w| &mut w.base.b_out[index], 1e-3),
                ));
            }

            // Tolerance is set by f32 central differencing, not by how exact the
            // gradient is. With `eps = 1e-3` the roundoff term is about
            // `f32::EPSILON * |loss| / eps` ~= 1e-4 * |loss|, and the loss here
            // is O(1), so absolute deviations of ~1e-4 are arithmetic noise. The
            // shipped `readout_gradient_matches_finite_difference` uses a bare
            // `< 1e-4` absolute bound for the same reason; this keeps that as
            // the floor and adds a relative bound so the check does not go
            // vacuous on large gradients.
            for (block, index, analytic, numerical) in checks {
                let absolute = (analytic - numerical).abs();
                let scale = analytic.abs().max(numerical.abs()).max(1e-5);
                let relative = absolute / scale;
                assert!(
                    absolute < 2e-4 || relative < 0.05,
                    "{} {block}[{index}]: analytic {analytic:e} vs numerical {numerical:e} \
                     (absolute {absolute:e}, relative {relative:.4})",
                    arm.label(),
                );
            }
        }
    }

    /// The recurrent drive must read the previous timestep's spikes, not a
    /// mixture of previous and current ones.
    ///
    /// Reproduces the forward independently with an explicit `s(t-1)` snapshot
    /// and demands bit-equality of the membrane trace. Under the aliasing bug
    /// this differed by ~4e-1 against a unit threshold and flipped spikes.
    #[test]
    fn recurrent_drive_uses_previous_timestep_spikes() {
        let sample = sample();
        for arm in [MatchedArm::REC_FIXED, MatchedArm::REC_ALIF] {
            let weights = arm_weights(arm, 91);
            let (forward, _) = loss_and_gradient_arm(&weights, &sample).unwrap();

            let hidden = weights.base.hidden;
            let n_inputs = weights.base.n_inputs;
            let alpha = (-sample.dt_ms / MATCHED_PHYSICAL_TAU_MS).exp();
            let rho = (-1.0_f32 / weights.tau_a).exp();
            let mut previous_u = vec![0.0_f32; hidden];
            let mut previous_s = vec![0.0_f32; hidden];
            let mut adaptation = vec![0.0_f32; hidden];

            for (t, frame) in sample.frames.iter().enumerate() {
                // The whole point: s(t-1) is frozen before any unit updates.
                let snapshot = previous_s.clone();
                if arm.adaptive {
                    for h in 0..hidden {
                        adaptation[h] = rho * adaptation[h] + snapshot[h];
                    }
                }
                let mut next_u = vec![0.0_f32; hidden];
                let mut next_s = vec![0.0_f32; hidden];
                for h in 0..hidden {
                    let mut accumulator = alpha * previous_u[h] * (1.0 - snapshot[h]);
                    for &(channel, count) in frame {
                        accumulator += weights.base.w_in[h * n_inputs + channel] * count;
                    }
                    // `j` indexes both `w_rec` and `snapshot`; the ascending
                    // order is what makes this sum reproducible bit for bit.
                    #[allow(clippy::needless_range_loop)]
                    for j in 0..hidden {
                        accumulator += weights.w_rec[h * hidden + j] * snapshot[j];
                    }
                    let threshold = if arm.adaptive {
                        MATCHED_THRESHOLD + weights.beta_a * adaptation[h]
                    } else {
                        MATCHED_THRESHOLD
                    };
                    next_u[h] = accumulator;
                    next_s[h] = f32::from(accumulator >= threshold);
                    assert_eq!(
                        forward.membrane[t * hidden + h],
                        accumulator,
                        "{} membrane mismatch at t={t} h={h}",
                        arm.label(),
                    );
                }
                previous_u = next_u;
                previous_s = next_s;
            }
        }
    }

    /// GATE F. The general path must reproduce the shipped reference exactly.
    #[test]
    fn ff_fixed_matches_shipped_reference() {
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let sample = sample();
        let (expected_forward, expected_gradient) =
            shipped_loss_and_gradient(&base, &sample).expect("shipped reference");
        let weights = ArmWeights::feedforward(base);
        let (forward, gradient) = loss_and_gradient_arm(&weights, &sample).expect("arm path");
        assert_eq!(expected_forward.membrane, forward.membrane, "membrane");
        assert_eq!(expected_forward.spikes, forward.spikes, "spikes");
        assert_eq!(expected_forward.rates, forward.rates, "rates");
        assert_eq!(expected_forward.logits, forward.logits, "logits");
        assert_eq!(
            expected_forward.loss.to_bits(),
            forward.loss.to_bits(),
            "loss"
        );
        // `prediction` was omitted here originally, which left the two paths'
        // `argmax` implementations free to diverge on tied or non-finite logits
        // — and they did. It feeds `accuracy`, `majority_prediction` and
        // `classes_predicted`, all Gate F compared fields.
        assert_eq!(
            expected_forward.prediction, forward.prediction,
            "prediction"
        );
        assert_eq!(expected_gradient.w_in, gradient.base.w_in, "grad_w_in");
        assert_eq!(expected_gradient.w_out, gradient.base.w_out, "grad_w_out");
        assert_eq!(expected_gradient.b_out, gradient.base.b_out, "grad_b_out");
        assert!(
            gradient.w_rec.is_empty(),
            "ff+fixed must carry no recurrent block"
        );
    }

    #[test]
    fn prepared_weight_layout_is_bit_identical_to_the_public_path() {
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let config = AttentionConfig::new(32, 4).expect("attention config");
        let attention =
            AttentionParams::deterministic(24, 20, config, 92).expect("attention parameters");
        let weights =
            ArmWeights::new_attentive(base, MatchedArm::FF_FIXED_ATTN, Vec::new(), attention)
                .expect("attention arm");
        let sample = sample();
        let expected =
            loss_and_gradient_arm_scaled(&weights, &sample, 1.0).expect("ordinary layout");
        let layout = ArmWeightLayout::prepare(&weights);
        let actual = loss_and_gradient_arm_scaled_prepared(&weights, &layout, &sample, 1.0)
            .expect("prepared layout");
        assert_eq!(expected, actual);
    }

    /// GATE F, storage half. Existing SHDWGT1 files must round-trip untouched.
    #[test]
    fn v1_round_trip_is_byte_identical() {
        let directory = std::env::temp_dir().join("shd-arm-v1-roundtrip");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("weights.bin");
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        base.save(&path).unwrap();
        let shipped_bytes = std::fs::read(&path).unwrap();

        let loaded = ArmWeights::load(&path).unwrap();
        assert_eq!(loaded.arm, MatchedArm::FF_FIXED);
        assert!(loaded.w_rec.is_empty());
        assert_eq!(loaded.base, base);

        let rewritten = directory.join("weights-rewritten.bin");
        loaded.save(&rewritten).unwrap();
        assert_eq!(
            shipped_bytes,
            std::fs::read(&rewritten).unwrap(),
            "SHDWGT1 bytes changed"
        );
    }

    #[test]
    fn v2_round_trip_preserves_recurrent_block() {
        let directory = std::env::temp_dir().join("shd-arm-v2-roundtrip");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("weights.bin");
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let hidden = base.hidden;
        let w_rec: Vec<f32> = (0..hidden * hidden).map(|i| (i as f32) * 1e-3).collect();
        let weights = ArmWeights::new(base, MatchedArm::REC_ALIF, w_rec).unwrap();
        weights.save(&path).unwrap();
        let loaded = ArmWeights::load(&path).unwrap();
        assert_eq!(loaded, weights);
        for h in 0..hidden {
            assert_eq!(loaded.w_rec[h * hidden + h], 0.0, "diagonal must stay zero");
        }
    }

    #[test]
    fn every_arm_changes_the_spike_train() {
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let sample = sample();
        let hidden = base.hidden;
        let baseline = loss_and_gradient_arm(&ArmWeights::feedforward(base.clone()), &sample)
            .unwrap()
            .0
            .spikes;
        for arm in [
            MatchedArm::FF_ALIF,
            MatchedArm::REC_FIXED,
            MatchedArm::REC_ALIF,
        ] {
            let w_rec = if arm.recurrent {
                (0..hidden * hidden)
                    .map(|i| ((i % 17) as f32 - 8.0) * 2e-2)
                    .collect()
            } else {
                Vec::new()
            };
            let weights = ArmWeights::new(base.clone(), arm, w_rec).unwrap();
            let spikes = loss_and_gradient_arm(&weights, &sample).unwrap().0.spikes;
            assert_ne!(
                baseline,
                spikes,
                "arm {} did not change spiking",
                arm.label()
            );
        }
    }

    /// FNV-1a over the raw bit patterns, so the pin is bit-exact rather than
    /// tolerance-based. Printing a hash keeps the pinned constants readable;
    /// printing 48*48 floats would not.
    fn fnv1a_f32(values: &[f32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for value in values {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x100_0000_01b3);
            }
        }
        hash
    }

    /// Wider and denser than [`sample`], so the pin below actually exercises
    /// the `hidden * hidden` recurrent loops rather than a near-degenerate
    /// corner of them.
    fn dense_fixture(arm: MatchedArm) -> (MatchedShdSample, ArmWeights) {
        let hidden = 48;
        let n_inputs = 60;
        let mut frames = Vec::new();
        for t in 0..40 {
            let mut frame = Vec::new();
            for k in 0..14 {
                frame.push(((t * 13 + k * 7) % n_inputs, 1.0 + (k % 3) as f32));
            }
            frames.push(frame);
        }
        let sample = MatchedShdSample {
            label: 5,
            frames,
            n_inputs,
            dt_ms: 4.0,
            hidden_time_permutation: None,
        };
        let base = MatchedWeights::deterministic(n_inputs, hidden, 20, 4242);
        let w_rec = if arm.recurrent {
            (0..hidden * hidden)
                .map(|i| (((i % 23) as f32) - 11.0) * 9e-3)
                .collect()
        } else {
            Vec::new()
        };
        (sample, ArmWeights::new(base, arm, w_rec).unwrap())
    }

    /// Bit-pin of every arm's forward and backward, at a non-degenerate density.
    ///
    /// # Why this exists
    ///
    /// Gate F regresses recorded cells, and **every recorded cell is
    /// `ff+fixed`** — 216 of them. The other three arms have no recorded output
    /// at all, so a change to the shared kernel could silently alter
    /// `rec+fixed`, `ff+alif` or `rec+alif` and every gate in the repository
    /// would still pass. That is the same shape of hole that let the recurrent
    /// aliasing defect survive (see
    /// `DEFECT_2026-08-03_RECURRENT_ARM_FORWARD_BACKWARD_MISMATCH.md`), and it
    /// is the reason the recurrent kernel could not be optimised until now.
    ///
    /// These constants were captured from the kernel *after* that defect was
    /// fixed and after `recurrent_drive_uses_previous_timestep_spikes` had
    /// independently confirmed the forward. They pin behaviour, not
    /// correctness: if a deliberate model change lands, re-pin them in the same
    /// commit and say so. If they move for any other reason, the kernel changed
    /// when it should not have.
    ///
    /// The spike-density assertion is load bearing. A pin taken over a fixture
    /// where nothing spikes — or everything does — would hash a constant and
    /// catch nothing, and in particular would not exercise a sparse recurrent
    /// path at all.
    #[test]
    fn every_arm_forward_and_backward_is_bit_pinned() {
        // (arm, membrane, spikes, logits, grad_w_in, grad_w_out, grad_w_rec)
        let pinned: [(MatchedArm, [u64; 6]); 4] = [
            (MatchedArm::FF_FIXED, PIN_FF_FIXED),
            (MatchedArm::FF_ALIF, PIN_FF_ALIF),
            (MatchedArm::REC_FIXED, PIN_REC_FIXED),
            (MatchedArm::REC_ALIF, PIN_REC_ALIF),
        ];
        let mut failures = Vec::new();
        for (arm, expected) in pinned {
            let (sample, weights) = dense_fixture(arm);
            let (forward, gradient) = loss_and_gradient_arm(&weights, &sample).unwrap();

            let density = forward.spikes.iter().sum::<f32>() / forward.spikes.len() as f32;
            assert!(
                (0.05..=0.95).contains(&density),
                "{} fixture is degenerate: spike density {density:.4}. A pin over an \
                 all-on or all-off spike train exercises nothing.",
                arm.label(),
            );

            let observed = [
                fnv1a_f32(&forward.membrane),
                fnv1a_f32(&forward.spikes),
                fnv1a_f32(&forward.logits),
                fnv1a_f32(&gradient.base.w_in),
                fnv1a_f32(&gradient.base.w_out),
                fnv1a_f32(&gradient.w_rec),
            ];
            if observed != expected {
                // Print rather than assert, so one run reports every arm that
                // moved and the re-pin is a single copy-paste.
                println!(
                    "    const PIN_{}: [u64; 6] = {:#018x?};",
                    arm.label().to_uppercase().replace(['+', '-'], "_"),
                    observed,
                );
                failures.push(arm.label());
            }
        }
        assert!(
            failures.is_empty(),
            "kernel output moved for {failures:?}; re-pin from the log above"
        );
    }

    // Captured 2026-08-03 from the post-defect-fix kernel. The trailing entry is
    // `grad_w_rec`; for the feed-forward arms that block is empty, so both hash
    // to the bare FNV offset basis — that is expected, not a copy-paste slip.
    const PIN_FF_FIXED: [u64; 6] = [
        0x59bad35bf85e82b6,
        0xb09c4cee717f9978,
        0x0e2e65b8ce75b73d,
        0x87bfb0ba05863c41,
        0x360a16ae918846c2,
        0xcbf29ce484222325,
    ];
    const PIN_FF_ALIF: [u64; 6] = [
        0xc52ad841b5a668b8,
        0x5a6e0d090d97e165,
        0xe9bbdf274c440735,
        0x20f6ebf507e3fa84,
        0x3e6678e3a6285023,
        0xcbf29ce484222325,
    ];
    const PIN_REC_FIXED: [u64; 6] = [
        0x3655a2f23174aa02,
        0x796b1eeee0df6ab5,
        0x6a4c8fd824ae0122,
        0xb99751dc9e12ff9e,
        0x8d6f14d7bafb159d,
        0x1be22a5c0af9ce93,
    ];
    /// Bit-pin of the four attention arms, for the same reason the base arms
    /// are pinned: they have no recorded cells anywhere, so without this a
    /// change to the attention kernel would pass every gate in the repository.
    ///
    /// The seventh entry is the attention read-out's own gradient, hashed over
    /// `AttentionGradient::iter_all` — `w_e`, then each block's `w_q, w_k, w_v,
    /// w_o`, then `w_a`. Pinning only the base blocks would leave the entire
    /// attention gradient unpinned while the test read as complete.
    #[test]
    fn every_attention_arm_forward_and_backward_is_bit_pinned() {
        let pinned: [(MatchedArm, [u64; 7], [u64; 7]); 4] = [
            (
                MatchedArm::FF_FIXED_ATTN,
                PIN_FF_FIXED_ATTN_OPTIMISED,
                PIN_FF_FIXED_ATTN_UNOPTIMISED,
            ),
            (
                MatchedArm::FF_ALIF_ATTN,
                PIN_FF_ALIF_ATTN_OPTIMISED,
                PIN_FF_ALIF_ATTN_UNOPTIMISED,
            ),
            (
                MatchedArm::REC_FIXED_ATTN,
                PIN_REC_FIXED_ATTN_OPTIMISED,
                PIN_REC_FIXED_ATTN_UNOPTIMISED,
            ),
            (
                MatchedArm::REC_ALIF_ATTN,
                PIN_REC_ALIF_ATTN_OPTIMISED,
                PIN_REC_ALIF_ATTN_UNOPTIMISED,
            ),
        ];
        let mut failures = Vec::new();
        let mut sides: Vec<(&str, &str)> = Vec::new();
        for (arm, optimised, unoptimised) in pinned {
            let (sample, base_weights) = dense_fixture(MatchedArm {
                attention: false,
                ..arm
            });
            let weights = ArmWeights::new_attentive(
                base_weights.base.clone(),
                arm,
                base_weights.w_rec.clone(),
                attention_params(base_weights.base.hidden, base_weights.base.n_classes),
            )
            .unwrap();
            let (forward, gradient) = loss_and_gradient_arm(&weights, &sample).unwrap();

            let density = forward.spikes.iter().sum::<f32>() / forward.spikes.len() as f32;
            assert!(
                (0.05..=0.95).contains(&density),
                "{} fixture is degenerate: spike density {density:.4}",
                arm.label(),
            );
            let attention: Vec<f32> = gradient
                .attn
                .as_ref()
                .unwrap()
                .iter_all()
                .copied()
                .collect();
            assert!(
                attention.iter().any(|value| *value != 0.0),
                "{} produced an all-zero attention gradient; the pin would hash nothing",
                arm.label(),
            );

            let observed = [
                fnv1a_f32(&forward.membrane),
                fnv1a_f32(&forward.spikes),
                fnv1a_f32(&forward.logits),
                fnv1a_f32(&gradient.base.w_in),
                fnv1a_f32(&gradient.base.w_out),
                fnv1a_f32(&gradient.w_rec),
                fnv1a_f32(&attention),
            ];
            if observed == optimised {
                sides.push((arm.label(), "optimised"));
            } else if observed == unoptimised {
                sides.push((arm.label(), "unoptimised"));
            } else {
                println!(
                    "    const PIN_{}_<SIDE>: [u64; 7] = {:#018x?};",
                    arm.label().to_uppercase().replace(['+', '-'], "_"),
                    observed,
                );
                failures.push(arm.label());
            }
        }
        assert!(
            failures.is_empty(),
            "attention kernel output matches NEITHER pinned side for {failures:?}; the kernel \
             moved. Re-pin from the log above only after re-running \
             `tests/attention_w_in_independent.rs`, and record both sides — see the comment \
             below this test."
        );

        // A single build cannot be optimised for one arm and not another, so a
        // split verdict is a kernel change that happened to land on the other
        // side for some arms. Without this, such a change would pass.
        let first = sides[0].1;
        assert!(
            sides.iter().all(|(_, side)| *side == first),
            "arms disagree on which pinned side they match: {sides:?}; a single build must be \
             wholly one or the other, so this is a kernel change, not the opt-level split"
        );
    }

    // Two sides, because this kernel's output depends on the optimisation
    // level. Measured 2026-08-22; same source, same machine, only `-C
    // opt-level` varying:
    //
    //   | opt-level | 0 | 1 | 2 | 3 |
    //   |-----------|---|---|---|---|
    //   | side      | unoptimised | unoptimised | optimised | optimised |
    //
    // LTO and `codegen-units` are not involved — the flip reproduces in the
    // plain test profile with only `-C opt-level` changed. The *base* arms are
    // stable across all four levels; only the attention read-out moves, and
    // only in some entries: `ff+*+attn` in 3 and 6 (`grad_w_in` and the
    // attention gradient), `rec+*+attn` in 2 through 6.
    //
    // # The mechanism, identified 2026-08-22
    //
    // `shd_attention::positional_code` calls `phase.sin()` and `phase.cos()` on
    // the **same** argument. At opt-level >= 2 LLVM's libcall simplification
    // merges that pair into Darwin's combined `__sincosf_stret`; at 0 and 1 it
    // emits separate `sinf` and `cosf`. Confirmed in the emitted assembly —
    // `__sincosf_stret` is present at opt-level 3 and absent at 0 — and the two
    // routines are not bit-identical: on this fixture's 120 phases they
    // disagree by 1 ULP on 12 of them, which reproduces in a standalone C
    // program calling both against the same `f32` bit patterns.
    //
    // That 1 ULP lands in `z[0]`, the embedded input, before any matmul: a
    // stage-by-stage bisection of the forward shows the input spike train
    // hashing identically while `z[0]` already differs. From there it
    // propagates through `q`, `k`, `v`, the softmax and the context into the
    // gradients. It is also why only the attention read-out is affected —
    // `positional_code` is the only sin/cos in the arm path, so the base arms
    // are untouched — and why `-C llvm-args=--fp-contract=off` changed nothing:
    // FMA contraction was never involved.
    //
    // Do not repeat the claim in the workspace `Cargo.toml` that "determinism
    // is unaffected" — for this path it is not.
    //
    // # Linux is a third set of values — measured 2026-08-22, not inferred
    //
    // The split is **Darwin-specific, and Linux does not share either side.**
    //
    //   | platform | opt-level | path taken | values |
    //   |---|---|---|---|
    //   | Darwin | 0-1 | separate `sinf`/`cosf` | unoptimised pin |
    //   | Darwin | >=2 | `__sincosf_stret`      | optimised pin |
    //   | glibc 2.41 | any | `sincosf`          | **neither** |
    //
    // On glibc, `sincosf` and separate `sinf`/`cosf` agree on all 120 phases of
    // this fixture, so Linux has no opt-level split at all. But glibc's results
    // are not Darwin's: against the 40 positional rows, Linux differs from the
    // unoptimised side in 8 rows and from the optimised side in 4. Verified by
    // running the same C reproduction of `positional_code` under Debian glibc
    // 2.41 on **both** x86_64 and aarch64 — the two Linux arches agree with each
    // other exactly, so this is a libm difference, not an architecture one. The
    // harness was validated first by checking that the C table reproduces the
    // Rust optimised side bit-for-bit on Darwin.
    //
    // Consequences, both real:
    //
    //   * This test **will fail on a Linux host**, matching neither side. That
    //     is the pin working, not a spurious failure — the values genuinely
    //     differ there. Add a third measured side before running it in Linux
    //     CI; do not widen the tolerance and do not synthesise the constants,
    //     measure them.
    //   * Attention-arm cells recorded on Linux cannot be bit-identical to
    //     macOS-recorded ones, at any optimisation level. Gate F comparisons of
    //     attention cells are only meaningful within one platform until
    //     `positional_code` stops depending on the platform's libm. Fixing that
    //     changes release numerics and is a provenance event: a deliberate,
    //     recorded model change, not a cleanup.
    //
    // Re-pin in the same commit as any deliberate model change, and say so —
    // and re-record **both** sides, at `-C opt-level=0` and `--release`, or the
    // next reader inherits the same half-measurement. If these move for any
    // other reason, the kernel changed when it should not have; re-run the
    // derivation test before believing the new values.
    //
    // Entries 0 and 1 — membrane and spikes — are **identical** to the
    // corresponding non-attention pin above, for all four arms, on both sides.
    // That is the additive property under test, taken here on a denser fixture
    // than `a_zero_read_out_reduces_every_attention_arm_to_its_base_arm` uses:
    // the read-out cannot perturb the spiking forward.

    /// The optimised side: what the kernel produces at `-C opt-level` 2 and 3,
    /// which is every `--release` build. **These are the values the scientific
    /// record rests on** — `shd-instrument` and therefore every recorded cell
    /// and every Gate F re-run are release builds.
    const PIN_FF_FIXED_ATTN_OPTIMISED: [u64; 7] = [
        0x59bad35bf85e82b6,
        0xb09c4cee717f9978,
        0x487757e346dce48c,
        0x0ace797732b9d8a0,
        0xb05540e69e9d8df8,
        0xcbf29ce484222325,
        0x47a1aae01a70b513,
    ];
    const PIN_FF_ALIF_ATTN_OPTIMISED: [u64; 7] = [
        0xc52ad841b5a668b8,
        0x5a6e0d090d97e165,
        0x7a636a5eaf66b249,
        0xc3d91af299cbbfe9,
        0x0e63b260391d974d,
        0xcbf29ce484222325,
        0xc8ff17f64b6f02f5,
    ];
    const PIN_REC_FIXED_ATTN_OPTIMISED: [u64; 7] = [
        0x3655a2f23174aa02,
        0x796b1eeee0df6ab5,
        0xabd3e1ffcab8f355,
        0x7fbc19ae0e1acf86,
        0x9e0d03cf91deb59b,
        0x143c705a596d402c,
        0x6c80e1e83ee3c552,
    ];
    const PIN_REC_ALIF_ATTN_OPTIMISED: [u64; 7] = [
        0x17e9947421f4b648,
        0x69f2330042a9be55,
        0x0071d6a9ab3cbf1f,
        0xefef97afc5b89de2,
        0xf527765b4a8d01cf,
        0xa3e119c9e1b1b417,
        0x68cf094fc9d2b2a7,
    ];

    /// The unoptimised side: what the same source produces at `-C opt-level` 0
    /// and 1, which is a plain `cargo test`. Pinned so the default developer
    /// command is a real check rather than a permanent red, and so that the
    /// difference between the two sides stays a recorded quantity.
    const PIN_FF_FIXED_ATTN_UNOPTIMISED: [u64; 7] = [
        0x59bad35bf85e82b6,
        0xb09c4cee717f9978,
        0x487757e346dce48c,
        0x83541a2b6792da5e,
        0xb05540e69e9d8df8,
        0xcbf29ce484222325,
        0xa6d935b559f92964,
    ];
    const PIN_FF_ALIF_ATTN_UNOPTIMISED: [u64; 7] = [
        0xc52ad841b5a668b8,
        0x5a6e0d090d97e165,
        0x7a636a5eaf66b249,
        0xe8a344f7dd9d7873,
        0x0e63b260391d974d,
        0xcbf29ce484222325,
        0x8e5307da30382e06,
    ];
    const PIN_REC_FIXED_ATTN_UNOPTIMISED: [u64; 7] = [
        0x3655a2f23174aa02,
        0x796b1eeee0df6ab5,
        0xed3be5b13d7c9964,
        0xfe9dcc250c5302c9,
        0xc8ada25d7fe6513b,
        0xe0bdef08e6b7d2f4,
        0x91be1d618fe8525b,
    ];
    const PIN_REC_ALIF_ATTN_UNOPTIMISED: [u64; 7] = [
        0x17e9947421f4b648,
        0x69f2330042a9be55,
        0x75d956b694943eae,
        0x0aca7e135a8536dc,
        0x792176abaa648960,
        0x624e796a8ff00dc6,
        0x4df1538156afb8ec,
    ];

    const PIN_REC_ALIF: [u64; 6] = [
        0x17e9947421f4b648,
        0x69f2330042a9be55,
        0x60ac78982c23de22,
        0x0978488ade260646,
        0x8cfca1e0d90b5f30,
        0x700c85153e47b8db,
    ];

    /// The recurrent drive skips silent units, which is exact only because a
    /// spiking unit's membrane is strictly positive — and that follows from the
    /// firing threshold being strictly positive. The threshold lives in
    /// `shd_matched`, so a change there could silently invalidate an argument
    /// made in this file. Fail loudly instead.
    ///
    /// If the threshold ever legitimately goes to zero or below, the fix is to
    /// drop the skip (add every `j` back), not to relax this test.
    #[test]
    // Asserting on constants is the whole purpose here: this test exists to trip
    // if either constant is edited in `shd_matched`.
    #[allow(clippy::assertions_on_constants)]
    fn sparse_recurrent_skip_requires_a_positive_threshold() {
        assert!(
            MATCHED_THRESHOLD > 0.0,
            "MATCHED_THRESHOLD is {MATCHED_THRESHOLD}; the sparse recurrent drive assumes a \
             spiking unit has u >= threshold > 0, which is what rules out a -0.0 accumulator",
        );
        assert!(
            MATCHED_DEFAULT_BETA_A >= 0.0,
            "adaptation must only ever raise the threshold, never lower it below zero",
        );
    }

    /// `argmax` must agree with the shipped rule on every degenerate input, not
    /// just on well-separated logits.
    ///
    /// These cases are the ones that actually reach the instrument: a collapsed
    /// network produces all-equal logits, `-0.0` falls out of the kernel, and
    /// non-finite logits are reachable now that h512 gradients hit 1e29. The
    /// shipped expectations below are the recorded behaviour of
    /// `max_by(total_cmp)`, which produced the 216 cells.
    #[test]
    fn argmax_matches_the_shipped_rule_on_degenerate_logits() {
        let shipped = |values: &[f32]| -> usize {
            values
                .iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .map_or(0, |(index, _)| index)
        };
        let cases: [(&str, Vec<f32>); 7] = [
            ("all tied — a collapsed network", vec![0.0, 0.0, 0.0, 0.0]),
            ("tie at the maximum", vec![1.0, 3.0, 3.0, 2.0]),
            ("well separated", vec![1.0, 5.0, 3.0]),
            ("negative zero against zero", vec![-0.0, 0.0]),
            ("NaN present", vec![1.0, f32::NAN, 3.0]),
            ("all NaN", vec![f32::NAN, f32::NAN]),
            ("infinity present", vec![1.0, f32::INFINITY, 3.0]),
        ];
        for (name, logits) in cases {
            assert_eq!(
                argmax(&logits),
                shipped(&logits),
                "{name}: the arm path must predict what the recorded cells did",
            );
        }
    }

    /// The f64 fallback must recover overflowed norms *without* perturbing any
    /// norm f32 could already represent.
    ///
    /// The second half is the load-bearing one: `mean_gradient_norm` is a Gate F
    /// compared field across 216 recorded cells, so a change in the last ulp
    /// here is a change to a registered result. Widening the accumulation
    /// unconditionally would do exactly that, which is why the fallback is
    /// gated on `!is_finite()`.
    #[test]
    fn l2_norm_widens_only_when_f32_overflows() {
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let mut weights = loss_and_gradient_arm(&ArmWeights::feedforward(base), &sample())
            .unwrap()
            .1
            .base;

        // Ordinary magnitudes: must be bit-identical to the naive f32 fold.
        let naive: f32 = weights
            .w_in
            .iter()
            .chain(weights.w_out.iter())
            .chain(weights.b_out.iter())
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        assert_eq!(
            weights.l2_norm().to_bits(),
            naive.to_bits(),
            "finite norms must not move: this field is compared by Gate F",
        );

        // A norm f32 can hold (~1e20) whose sum of squares (~1e40) it cannot.
        for value in weights.w_in.iter_mut() {
            *value = 0.0;
        }
        weights.w_in[0] = 1e20;
        weights.w_in[1] = 1e20;
        for value in weights.w_out.iter_mut().chain(weights.b_out.iter_mut()) {
            *value = 0.0;
        }
        let overflowing: f32 = weights.w_in.iter().map(|v| v * v).sum();
        assert!(
            overflowing.is_infinite(),
            "fixture must actually overflow f32"
        );

        let norm = weights.l2_norm();
        assert!(
            norm.is_finite(),
            "fallback must recover a representable norm"
        );
        let expected = (2.0_f64 * 1e40).sqrt() as f32;
        assert_eq!(
            norm.to_bits(),
            expected.to_bits(),
            "recovered norm is wrong"
        );

        // Genuinely beyond f32: still infinity, and correctly so.
        weights.w_in[0] = f32::MAX;
        weights.w_in[1] = f32::MAX;
        assert!(
            weights.l2_norm().is_infinite(),
            "a norm above f32::MAX must stay infinite rather than wrap",
        );
    }

    /// Attention weights for the fixtures above, with a non-degenerate `w_o`.
    ///
    /// `AttentionParams::deterministic` zeroes `w_o` on purpose (identity
    /// residual at initialisation), which would make every gradient inside a
    /// block exactly zero and the checks below vacuous.
    fn attention_params(hidden: usize, n_classes: usize) -> AttentionParams {
        let config = AttentionConfig::new(6, 1).unwrap();
        let mut params = AttentionParams::deterministic(hidden, n_classes, config, 771).unwrap();
        for block in params.blocks.iter_mut() {
            for (position, value) in block.w_o.iter_mut().enumerate() {
                *value = (((position % 13) as f32) - 6.0) * 2e-2;
            }
        }
        params
    }

    /// An attention arm with `w_a = 0` must be its own base arm, numerically.
    ///
    /// This is the structural guarantee the axis rests on: attention is
    /// **additive on top of** the rate read-out, never a replacement for it, so
    /// a difference between `ff+fixed` and `ff+fixed+attn` can only come from
    /// the attention read-out having learned something — never from the
    /// spiking forward having been perturbed by attaching it.
    #[test]
    fn a_zero_read_out_reduces_every_attention_arm_to_its_base_arm() {
        let sample = sample();
        for (base_arm, attention_arm) in MatchedArm::ALL.into_iter().zip(MatchedArm::ALL_ATTENTION)
        {
            let plain = arm_weights(base_arm, 91);
            let mut params = attention_params(plain.base.hidden, plain.base.n_classes);
            params.w_a.iter_mut().for_each(|value| *value = 0.0);
            let attentive = ArmWeights::new_attentive(
                plain.base.clone(),
                attention_arm,
                plain.w_rec.clone(),
                params,
            )
            .unwrap();

            let (expected, expected_gradient) = loss_and_gradient_arm(&plain, &sample).unwrap();
            let (observed, observed_gradient) = loss_and_gradient_arm(&attentive, &sample).unwrap();
            let label = attention_arm.label();
            assert_eq!(expected.membrane, observed.membrane, "{label} membrane");
            assert_eq!(expected.spikes, observed.spikes, "{label} spikes");
            assert_eq!(expected.rates, observed.rates, "{label} rates");
            assert_eq!(expected.logits, observed.logits, "{label} logits");
            assert_eq!(expected.loss, observed.loss, "{label} loss");
            assert_eq!(
                expected.prediction, observed.prediction,
                "{label} prediction"
            );
            assert_eq!(
                expected_gradient.base.w_in, observed_gradient.base.w_in,
                "{label} grad_w_in"
            );
            assert_eq!(
                expected_gradient.base.w_out, observed_gradient.base.w_out,
                "{label} grad_w_out"
            );
            assert_eq!(
                expected_gradient.w_rec, observed_gradient.w_rec,
                "{label} grad_w_rec"
            );
            // The read-out gradient is non-zero even at `w_a = 0`, which is what
            // lifts the arm off the reduction on the first optimiser step.
            let attention_gradient = observed_gradient.attn.as_ref().expect("attention gradient");
            assert!(
                attention_gradient.w_a.iter().any(|value| *value != 0.0),
                "{label} would never leave the zero read-out"
            );
        }
    }

    /// Attention parameters sit downstream of the spike threshold, so the loss
    /// is genuinely smooth in them and the finite-difference check is exact —
    /// the reason `w_in` and `w_rec` cannot be checked this way does not apply.
    /// Checked here at the arm level, on top of the module's own per-parameter
    /// check, so that the wiring into the logits and into `ds` is covered too.
    #[test]
    fn attention_parameters_match_finite_difference_through_the_arm() {
        let sample = sample();
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let params = attention_params(base.hidden, base.n_classes);
        let weights =
            ArmWeights::new_attentive(base, MatchedArm::FF_FIXED_ATTN, Vec::new(), params).unwrap();
        let (_, gradient) = loss_and_gradient_arm(&weights, &sample).unwrap();
        let attention = gradient.attn.as_ref().unwrap();

        let mut checks: Vec<(String, f32, f32)> = Vec::new();
        for index in [0_usize, 37, 91] {
            checks.push((
                format!("w_e[{index}]"),
                attention.w_e[index],
                numerical_gradient(
                    &weights,
                    &sample,
                    |w| &mut w.attn.as_mut().unwrap().w_e[index],
                    1e-3,
                ),
            ));
        }
        for index in [0_usize, 17, 41] {
            checks.push((
                format!("w_a[{index}]"),
                attention.w_a[index],
                numerical_gradient(
                    &weights,
                    &sample,
                    |w| &mut w.attn.as_mut().unwrap().w_a[index],
                    1e-3,
                ),
            ));
        }
        for index in [0_usize, 11, 29] {
            checks.push((
                format!("w_v[{index}]"),
                attention.blocks[0].w_v[index],
                numerical_gradient(
                    &weights,
                    &sample,
                    |w| &mut w.attn.as_mut().unwrap().blocks[0].w_v[index],
                    1e-3,
                ),
            ));
            checks.push((
                format!("w_o[{index}]"),
                attention.blocks[0].w_o[index],
                numerical_gradient(
                    &weights,
                    &sample,
                    |w| &mut w.attn.as_mut().unwrap().blocks[0].w_o[index],
                    1e-3,
                ),
            ));
        }
        for (name, analytic, numerical) in checks {
            let absolute = (analytic - numerical).abs();
            let scale = analytic.abs().max(numerical.abs()).max(1e-5);
            assert!(
                absolute < 2e-4 || absolute / scale < 0.05,
                "{name}: analytic {analytic:e} vs numerical {numerical:e} (absolute {absolute:e})"
            );
        }
    }

    /// The `+attn` arms are the reason `ds` is no longer constant in `t`. If the
    /// gradient reaching `w_in` were still the same signal at every timestep,
    /// the arm would be adding parameters and nothing else.
    #[test]
    fn attention_makes_the_input_gradient_depend_on_more_than_the_rate() {
        let sample = sample();
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let plain = ArmWeights::feedforward(base.clone());
        let attentive = ArmWeights::new_attentive(
            base,
            MatchedArm::FF_FIXED_ATTN,
            Vec::new(),
            attention_params(24, 20),
        )
        .unwrap();
        let (plain_forward, plain_gradient) = loss_and_gradient_arm(&plain, &sample).unwrap();
        let (attentive_forward, attentive_gradient) =
            loss_and_gradient_arm(&attentive, &sample).unwrap();
        // Same spiking forward: only the read-out and the credit signal moved.
        assert_eq!(plain_forward.spikes, attentive_forward.spikes);
        assert_ne!(
            plain_gradient.base.w_in, attentive_gradient.base.w_in,
            "attention did not change the credit the hidden layer receives"
        );
    }

    /// GATE F, storage. `SHDWGT3` must round-trip, and the two older containers
    /// must be untouched by its existence.
    #[test]
    fn v3_round_trip_preserves_the_attention_block() {
        let directory = std::env::temp_dir().join("shd-arm-v3-roundtrip");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("weights.bin");
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let hidden = base.hidden;
        let w_rec: Vec<f32> = (0..hidden * hidden).map(|i| (i as f32) * 1e-3).collect();
        let weights = ArmWeights::new_attentive(
            base,
            MatchedArm::REC_ALIF_ATTN,
            w_rec,
            attention_params(hidden, 20),
        )
        .unwrap();
        weights.save(&path).unwrap();
        assert_eq!(
            &std::fs::read(&path).unwrap()[..8],
            MATCHED_WEIGHTS_MAGIC_V3,
            "attention arms must write SHDWGT3"
        );
        let loaded = ArmWeights::load(&path).unwrap();
        assert_eq!(loaded, weights);
        assert_eq!(
            loaded.attention_config(),
            Some(AttentionConfig::new(6, 1).unwrap())
        );
    }

    /// GATE F, storage. A default-variant attention arm must still write
    /// `SHDWGT3` after `SHDWGT4` existed, byte for byte.
    ///
    /// This is the clause that keeps every archived weight file and every
    /// reproduction of it valid. If a read-out variant word leaked into the
    /// default container, every `init` invocation in the campaign would produce
    /// a different file from the one its cells were trained from, and the
    /// reproduction gate would fail on 784 cells for a reason that has nothing
    /// to do with any of them.
    #[test]
    fn a_default_read_out_still_writes_the_v3_container() {
        let directory = std::env::temp_dir().join("shd-arm-v4-default");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("weights.bin");
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let hidden = base.hidden;
        let weights = ArmWeights::new_attentive(
            base,
            MatchedArm::FF_FIXED_ATTN,
            Vec::new(),
            attention_params(hidden, 20),
        )
        .unwrap();
        weights.save(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..8], MATCHED_WEIGHTS_MAGIC_V3);
        let loaded = ArmWeights::load(&path).unwrap();
        assert_eq!(loaded, weights);
        loaded.save(&path).unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes,
            "a default-variant file must save back byte-identically"
        );
    }

    /// `SHDWGT4` round-trips every non-default variant, and only those.
    #[test]
    fn v4_round_trip_preserves_the_read_out_variant() {
        let directory = std::env::temp_dir().join("shd-arm-v4-roundtrip");
        std::fs::create_dir_all(&directory).unwrap();
        for variant in [
            ReadoutVariant {
                no_position: true,
                qk_norm: false,
            },
            ReadoutVariant {
                no_position: false,
                qk_norm: true,
            },
            ReadoutVariant {
                no_position: true,
                qk_norm: true,
            },
        ] {
            let path = directory.join(format!("weights-{}.bin", variant.code()));
            let base = MatchedWeights::deterministic(40, 24, 20, 91);
            let hidden = base.hidden;
            let config = AttentionConfig::with_variant(6, 1, variant).unwrap();
            let attn = AttentionParams::deterministic(hidden, 20, config, 5).unwrap();
            let weights =
                ArmWeights::new_attentive(base, MatchedArm::FF_FIXED_ATTN, Vec::new(), attn)
                    .unwrap();
            weights.save(&path).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(
                &bytes[..8],
                MATCHED_WEIGHTS_MAGIC_V4,
                "{variant:?} must write SHDWGT4"
            );
            let loaded = ArmWeights::load(&path).unwrap();
            assert_eq!(loaded, weights);
            assert_eq!(loaded.attention_config().unwrap().variant, variant);
            loaded.save(&path).unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), bytes, "{variant:?}");
        }
    }

    /// A `SHDWGT4` file carrying the default variant is refused rather than
    /// loaded and rewritten as `SHDWGT3`.
    ///
    /// Such a file would load fine and save back under a different magic with a
    /// different length — a weight file that does not reproduce itself, which
    /// is how a reproduction gate starts reporting a difference it cannot
    /// explain.
    #[test]
    fn a_v4_container_claiming_the_default_variant_is_refused() {
        let directory = std::env::temp_dir().join("shd-arm-v4-degenerate");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("weights.bin");
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let hidden = base.hidden;
        let config = AttentionConfig::with_variant(
            6,
            1,
            ReadoutVariant {
                no_position: true,
                qk_norm: false,
            },
        )
        .unwrap();
        let attn = AttentionParams::deterministic(hidden, 20, config, 5).unwrap();
        ArmWeights::new_attentive(base, MatchedArm::FF_FIXED_ATTN, Vec::new(), attn)
            .unwrap()
            .save(&path)
            .unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        // The variant word sits directly after `d_model` and `layers`, which
        // follow the base weights. Find it by value rather than by offset: the
        // code is 1 and there is exactly one such word after the header.
        let parameter_bytes =
            AttentionParams::deterministic(hidden, 20, AttentionConfig::new(6, 1).unwrap(), 5)
                .unwrap()
                .parameter_count()
                * 4;
        let offset = bytes.len() - parameter_bytes - 4;
        assert_eq!(
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()),
            1,
            "the variant word is not where this test expects it"
        );
        bytes[offset..offset + 4].copy_from_slice(&0_u32.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let error = ArmWeights::load(&path).expect_err("a default-variant V4 file must be refused");
        assert!(error.contains("SHDWGT3"), "{error}");
    }

    /// The two constructors must not be able to produce an arm whose tag and
    /// parameters disagree — that is how an arm reports as attentive while
    /// computing the base model.
    #[test]
    fn the_attention_tag_and_the_attention_parameters_cannot_disagree() {
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        assert!(ArmWeights::new(base.clone(), MatchedArm::FF_FIXED_ATTN, Vec::new()).is_err());
        assert!(ArmWeights::new_attentive(
            base.clone(),
            MatchedArm::FF_FIXED,
            Vec::new(),
            attention_params(24, 20)
        )
        .is_err());
        // Wrong width for the network it is attached to.
        assert!(ArmWeights::new_attentive(
            base,
            MatchedArm::FF_FIXED_ATTN,
            Vec::new(),
            attention_params(8, 20)
        )
        .is_err());
    }

    #[test]
    fn arm_labels_round_trip_through_parse() {
        for arm in MatchedArm::ALL.into_iter().chain(MatchedArm::ALL_ATTENTION) {
            assert_eq!(MatchedArm::parse(arm.label()).unwrap(), arm);
        }
        assert!(MatchedArm::parse("ff+fixed+attention").is_err());
    }

    #[test]
    fn recurrent_gradient_has_zero_diagonal() {
        let base = MatchedWeights::deterministic(40, 24, 20, 91);
        let hidden = base.hidden;
        let w_rec: Vec<f32> = (0..hidden * hidden)
            .map(|i| ((i % 13) as f32 - 6.0) * 1e-2)
            .collect();
        let weights = ArmWeights::new(base, MatchedArm::REC_ALIF, w_rec).unwrap();
        let (_, gradient) = loss_and_gradient_arm(&weights, &sample()).unwrap();
        for h in 0..hidden {
            assert_eq!(gradient.w_rec[h * hidden + h], 0.0);
        }
    }

    /// The default `tau_m` path is the constant path, bit for bit.
    ///
    /// `loss_and_gradient_arm_scaled_prepared` now delegates, so every one of
    /// the 784 archived cells is reproduced through an extra function call and
    /// an extra float argument. Nothing about that *should* move a bit, and this
    /// is where that stops being a should: the whole forward and the whole
    /// backward are compared as raw bit patterns, on every arm.
    #[test]
    fn the_default_tau_is_bit_identical_to_the_constant_path() {
        for arm in MatchedArm::ALL.into_iter().chain(MatchedArm::ALL_ATTENTION) {
            let (sample, weights) = tau_fixture(arm, false);
            let layout = ArmWeightLayout::prepare(&weights);
            let (constant_forward, constant_gradient) =
                loss_and_gradient_arm_scaled_prepared(&weights, &layout, &sample, 1.0).unwrap();
            let (tau_forward, tau_gradient) =
                loss_and_gradient_arm_tau(&weights, &layout, &sample, 1.0, MATCHED_PHYSICAL_TAU_MS)
                    .unwrap();
            assert_eq!(
                constant_forward.loss.to_bits(),
                tau_forward.loss.to_bits(),
                "{} loss",
                arm.label()
            );
            assert_eq!(
                constant_forward.membrane,
                tau_forward.membrane,
                "{} membrane",
                arm.label()
            );
            assert_eq!(
                constant_forward.spikes,
                tau_forward.spikes,
                "{} spikes",
                arm.label()
            );
            assert_eq!(constant_gradient, tau_gradient, "{} gradient", arm.label());
        }
    }

    /// A different `tau_m` is a different membrane, and a longer one fires more.
    ///
    /// The direction is the reason the ladder needs a saturation void rule
    /// registered before it runs: a longer membrane integrates more input
    /// before leaking it, so firing rates rise, and a rung that pins its units
    /// on is not a measurement of anything but its own threshold.
    /// A longer membrane fires more, **under purely excitatory drive**.
    ///
    /// The qualifier is not decoration. Written first against the signed Glorot
    /// weights every other fixture here uses, this assertion failed: at
    /// `dt = 4 ms` the total rate went 7.675 at `tau = 2.5` and 6.775 at
    /// `tau = 5`. With mixed-sign input a larger `alpha` retains inhibition as
    /// faithfully as it retains excitation, so the aggregate is not monotone in
    /// `tau` and there is no direction to assert.
    ///
    /// That is worth keeping in the file rather than deleting, because the
    /// ladder's registered void rule rests on the direction: it assumes longer
    /// membranes push `saturated_fraction` up. They do, where the drive is
    /// excitatory — and SHD's input weights are not constrained to be. The rule
    /// is therefore registered as a threshold on the measured
    /// `saturated_fraction`, not as a prediction about which rung will trip it.
    #[test]
    fn a_longer_membrane_fires_more_under_excitatory_drive() {
        let (sample, weights) = tau_fixture(MatchedArm::FF_FIXED, true);
        let layout = ArmWeightLayout::prepare(&weights);
        let mut previous = 0.0_f32;
        for tau_m in [2.5_f32, 5.0, 10.05, 20.0, 40.0] {
            let (forward, _) =
                loss_and_gradient_arm_tau(&weights, &layout, &sample, 1.0, tau_m).unwrap();
            let rate: f32 = forward.rates.iter().sum();
            assert!(
                rate >= previous,
                "tau {tau_m} fired {rate} against the shorter membrane's {previous}"
            );
            previous = rate;
        }
        assert!(previous > 0.0, "nothing in this fixture fired at all");
    }

    /// A fixture that works on every arm, including the attentive ones, and can
    /// be made purely excitatory.
    fn tau_fixture(arm: MatchedArm, excitatory: bool) -> (MatchedShdSample, ArmWeights) {
        let (hidden, n_inputs, n_classes) = (24_usize, 30_usize, 8_usize);
        let frames: Vec<Vec<(usize, f32)>> = (0..40)
            .map(|t| {
                (0..10)
                    .map(|k| ((t * 13 + k * 7) % n_inputs, 1.0 + (k % 3) as f32))
                    .collect()
            })
            .collect();
        let sample = MatchedShdSample::new(5, frames, n_inputs, 4.0);
        let mut base = MatchedWeights::deterministic(n_inputs, hidden, n_classes, 4242);
        if excitatory {
            for value in base.w_in.iter_mut() {
                *value = value.abs();
            }
        }
        let w_rec = if arm.recurrent {
            (0..hidden * hidden)
                .map(|index| (((index % 23) as f32) - 11.0) * 9e-3)
                .collect()
        } else {
            Vec::new()
        };
        let weights = if arm.attention {
            let attn = AttentionParams::deterministic(
                hidden,
                n_classes,
                AttentionConfig::new(4, 1).unwrap(),
                77,
            )
            .unwrap();
            ArmWeights::new_attentive(base, arm, w_rec, attn).unwrap()
        } else {
            ArmWeights::new(base, arm, w_rec).unwrap()
        };
        (sample, weights)
    }

    /// A membrane constant that is not a time is refused rather than producing
    /// an `alpha` of NaN or 1.0.
    #[test]
    fn a_degenerate_membrane_constant_is_refused() {
        let (sample, weights) = dense_fixture(MatchedArm::FF_FIXED);
        let layout = ArmWeightLayout::prepare(&weights);
        for tau_m in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            assert!(
                loss_and_gradient_arm_tau(&weights, &layout, &sample, 1.0, tau_m).is_err(),
                "tau {tau_m} was accepted"
            );
            assert!(
                forward_arm_tau(&weights, &layout, &sample, tau_m).is_err(),
                "forward_arm_tau accepted degenerate tau {tau_m}"
            );
        }
    }

    #[test]
    fn forward_only_and_workspace_paths_are_bit_identical_for_all_eight_arms() {
        let mut ws = ArmWorkspace::default();
        let arms: Vec<MatchedArm> = MatchedArm::ALL
            .into_iter()
            .chain(MatchedArm::ALL_ATTENTION)
            .collect();
        assert_eq!(arms.len(), 8);
        let mut runs_checked = 0usize;
        for arm in arms {
            let (base_sample, base_weights) = dense_fixture(MatchedArm {
                attention: false,
                ..arm
            });
            let weights = if arm.attention {
                ArmWeights::new_attentive(
                    base_weights.base.clone(),
                    arm,
                    base_weights.w_rec.clone(),
                    attention_params(base_weights.base.hidden, base_weights.base.n_classes),
                )
                .unwrap()
            } else {
                base_weights
            };
            let layout = ArmWeightLayout::prepare(&weights);

            let mut shorter = base_sample.clone();
            shorter.frames.truncate(9);
            let mut longer = base_sample.clone();
            longer
                .frames
                .extend_from_slice(&base_sample.frames[..7.min(base_sample.frames.len())]);

            for sample in [&longer, &shorter, &base_sample] {
                let (ref_fwd, ref_grad) =
                    loss_and_gradient_arm_tau(&weights, &layout, sample, 0.7, 9.5).unwrap();
                let (only_fwd, attn_cache) =
                    forward_arm_tau(&weights, &layout, sample, 9.5).unwrap();
                let (ws_loss, ws_grad) = loss_only_and_gradient_arm_tau_with_workspace(
                    &weights, &layout, sample, 0.7, 9.5, &mut ws,
                )
                .unwrap();

                assert_eq!(attn_cache.is_some(), arm.attention);
                assert_eq!(only_fwd.prediction, ref_fwd.prediction);
                assert_eq!(only_fwd.loss.to_bits(), ref_fwd.loss.to_bits());
                assert_eq!(ws_loss.to_bits(), ref_fwd.loss.to_bits());
                assert_eq!(
                    only_fwd
                        .membrane
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    ref_fwd
                        .membrane
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                );
                assert_eq!(
                    only_fwd
                        .spikes
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    ref_fwd
                        .spikes
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                );
                assert_eq!(
                    only_fwd
                        .rates
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    ref_fwd
                        .rates
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                );
                assert_eq!(
                    only_fwd
                        .logits
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    ref_fwd
                        .logits
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                );
                assert_eq!(
                    ws_grad
                        .base
                        .w_in
                        .iter()
                        .chain(&ws_grad.base.w_out)
                        .chain(&ws_grad.base.b_out)
                        .chain(&ws_grad.w_rec)
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    ref_grad
                        .base
                        .w_in
                        .iter()
                        .chain(&ref_grad.base.w_out)
                        .chain(&ref_grad.base.b_out)
                        .chain(&ref_grad.w_rec)
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                );
                if let (Some(wa), Some(ra)) = (&ws_grad.attn, &ref_grad.attn) {
                    assert_eq!(
                        wa.iter_all().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ra.iter_all().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    );
                }
                runs_checked += 1;
            }
        }
        assert_eq!(runs_checked, 24);
    }

    /// Operands chosen so a wrong `axpy_into` cannot hide: signed zeros,
    /// subnormals, the largest and smallest normals, infinities, NaN, and the
    /// triple `(dst, src, scale)` below for which a fused multiply-add and a
    /// rounded multiply followed by an add give different answers.
    fn axpy_operands() -> Vec<f32> {
        let x = 1.0_f32 + 2.0_f32.powi(-12);
        // `x * x` is `1 + 2^-11 + 2^-24`, a tie that rounds to `1 + 2^-11`.
        let rounded_square = x * x;
        vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            3.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MIN_POSITIVE / 4.0,
            -f32::MIN_POSITIVE / 8.0,
            f32::from_bits(1),
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            x,
            -rounded_square,
            0.1,
            -1.234_567_9e-7,
        ]
    }

    fn axpy_scalar_oracle(dst: &mut [f32], scale: f32, src: &[f32]) {
        for index in 0..dst.len() {
            let product = src[index] * scale;
            dst[index] += product;
        }
    }

    fn same_bits_or_both_nan(left: f32, right: f32) -> bool {
        (left.is_nan() && right.is_nan()) || left.to_bits() == right.to_bits()
    }

    /// `axpy_into` is the one kernel the two hot loops of every base cell now
    /// share (input drive forward, `grad_w_in` backward). It must equal the
    /// scalar `dst + src * scale` bit for bit at every length - below a
    /// vector, exactly one, odd tails, several - and every operand class.
    #[test]
    fn scalar_oracle_for_axpy_into() {
        let operands = axpy_operands();
        let mut compared = 0_usize;
        for length in 0..=37 {
            for &scale in &operands {
                let src: Vec<f32> = (0..length)
                    .map(|i| operands[(i * 7 + 3) % operands.len()])
                    .collect();
                let start: Vec<f32> = (0..length)
                    .map(|i| operands[(i * 5 + 1) % operands.len()])
                    .collect();
                let mut got = start.clone();
                let mut want = start.clone();
                axpy_into(&mut got, scale, &src);
                axpy_scalar_oracle(&mut want, scale, &src);
                for index in 0..length {
                    assert!(
                        same_bits_or_both_nan(got[index], want[index]),
                        "length {length} scale {scale:e} index {index}: got {:#010x} want {:#010x}",
                        got[index].to_bits(),
                        want[index].to_bits(),
                    );
                    compared += 1;
                }
            }
        }
        // Every element of every length under every scale: the loops ran.
        assert_eq!(compared, operands.len() * (0..=37).sum::<usize>());
    }

    /// The failure this kernel must never have: a contraction into one fused
    /// multiply-add. With `x = 1 + 2^-12` the exact `x * x` is `1 + 2^-11 +
    /// 2^-24`; two roundings give exactly `0` after cancelling the rounded
    /// square, one rounding gives `2^-24`. Run over every alignment so the
    /// vector body and the scalar tail are both exercised.
    #[test]
    fn axpy_into_rounds_the_product_before_the_add() {
        let x = 1.0_f32 + 2.0_f32.powi(-12);
        let rounded_square = x * x;
        // A fused multiply-add rounds once: the exact product (13 significant
        // bits squared fits an f64) minus the rounded square is `2^-24`.
        let fused = (f64::from(x) * f64::from(x) - f64::from(rounded_square)) as f32;
        assert_eq!(fused, 2.0_f32.powi(-24));
        assert_ne!(fused.to_bits(), 0.0_f32.to_bits());
        for length in 1..=19 {
            let mut dst = vec![-rounded_square; length];
            axpy_into(&mut dst, x, &vec![x; length]);
            for value in dst {
                assert_eq!(value.to_bits(), 0.0_f32.to_bits());
            }
        }
    }

    /// The tiled transpose must equal the naive double loop at every shape that
    /// splits a tile differently: smaller than a tile, exactly one, one over,
    /// ragged on either axis, and degenerate. It moves bit patterns, so every
    /// cell is compared by bits and the source holds distinct values, signed
    /// zeros and NaN payloads - a dropped, duplicated or misplaced cell shows.
    #[test]
    fn blocked_transpose_matches_the_naive_loop() {
        fn naive(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
            let mut dst = vec![0.0_f32; rows * cols];
            for row in 0..rows {
                for col in 0..cols {
                    dst[col * rows + row] = src[row * cols + col];
                }
            }
            dst
        }
        let shapes = [
            (0, 0),
            (4, 4),
            (8, 12),
            (20, 28),
            (7, 9),
            (0, 5),
            (5, 0),
            (1, 1),
            (1, 17),
            (17, 1),
            (15, 16),
            (16, 16),
            (16, 17),
            (17, 16),
            (17, 17),
            (31, 33),
            (33, 31),
            (48, 64),
            (700, 24),
            (140, 130),
        ];
        let mut compared = 0_usize;
        for (rows, cols) in shapes {
            let src: Vec<f32> = (0..rows * cols)
                .map(|index| match index % 5 {
                    0 => f32::from_bits(0x7fc0_0000 | index as u32),
                    1 => -0.0,
                    _ => index as f32 + 0.25,
                })
                .collect();
            let want = naive(&src, rows, cols);
            let mut got = vec![f32::from_bits(0xdead_beef); rows * cols];
            transpose_blocked(&src, rows, cols, &mut got);
            let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_bits, want_bits, "shape {rows}x{cols}");
            assert_eq!(
                transpose_rows_to_columns(&src, rows, cols)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                want_bits,
                "shape {rows}x{cols} via transpose_rows_to_columns"
            );
            compared += 1;
        }
        // One comparison pair per shape: the loop ran over all of them.
        assert_eq!(compared, shapes.len());
    }

    /// Scale is an operand, not a constant of the kernel: `-0.0` must flow
    /// through the product (`-0.0 * 1.0 = -0.0`, and `-0.0 + -0.0 = -0.0`).
    #[test]
    fn axpy_into_preserves_negative_zero() {
        let mut dst = vec![-0.0_f32; 9];
        axpy_into(&mut dst, -0.0, &[1.0; 9]);
        assert!(dst.iter().all(|v| v.to_bits() == (-0.0_f32).to_bits()));
        let mut dst = vec![0.0_f32; 9];
        axpy_into(&mut dst, -0.0, &[1.0; 9]);
        assert!(dst.iter().all(|v| v.to_bits() == 0.0_f32.to_bits()));
    }

    #[test]
    fn forward_arm_tau_counted_is_bit_identical_and_exact_across_all_arms() {
        for arm in MatchedArm::ALL.into_iter().chain(MatchedArm::ALL_ATTENTION) {
            let (sample, base_weights) = dense_fixture(MatchedArm {
                attention: false,
                ..arm
            });
            let weights = if arm.attention {
                ArmWeights::new_attentive(
                    base_weights.base.clone(),
                    arm,
                    base_weights.w_rec.clone(),
                    attention_params(base_weights.base.hidden, base_weights.base.n_classes),
                )
                .expect("attention weights")
            } else {
                base_weights
            };
            let hidden = weights.base.hidden;
            let n_classes = weights.base.n_classes;
            let t_steps = sample.frames.len();
            let input_events: u64 = sample.frames.iter().map(|f| f.len() as u64).sum();

            let layout = ArmWeightLayout::prepare(&weights);
            let (plain, _) = forward_arm_tau(&weights, &layout, &sample, MATCHED_PHYSICAL_TAU_MS)
                .expect("plain forward");
            let (counted, _, ops) =
                forward_arm_tau_counted(&weights, &layout, &sample, MATCHED_PHYSICAL_TAU_MS)
                    .expect("counted forward");

            assert_eq!(plain.prediction, counted.prediction, "arm {}", arm.label());
            assert_eq!(
                plain.loss.to_bits(),
                counted.loss.to_bits(),
                "arm {}",
                arm.label()
            );
            assert_eq!(
                plain
                    .membrane
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                counted
                    .membrane
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "membrane bits arm {}",
                arm.label()
            );
            assert_eq!(
                plain.spikes.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                counted
                    .spikes
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "spikes bits arm {}",
                arm.label()
            );
            assert_eq!(
                plain.rates.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                counted
                    .rates
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "rates bits arm {}",
                arm.label()
            );
            assert_eq!(
                plain.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                counted
                    .logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "logits bits arm {}",
                arm.label()
            );

            // Verify exact AC/MAC accounting against analytical formulas.
            let rec_spikes: u64 = if arm.recurrent {
                (0..t_steps - 1)
                    .map(|t| {
                        counted.spikes[t * hidden..(t + 1) * hidden]
                            .iter()
                            .filter(|&&sp| sp != 0.0)
                            .count() as u64
                    })
                    .sum()
            } else {
                0
            };
            let total_spikes: u64 = counted.spikes.iter().filter(|&&sp| sp != 0.0).count() as u64;
            let attn_cfg = weights.attn.as_ref().map(|p| p.config);
            let expected_ac = (input_events + rec_spikes) * hidden as u64
                + attn_cfg.map_or(0, |c| total_spikes * c.d_model as u64);
            let expected_routing =
                input_events + rec_spikes + if attn_cfg.is_some() { total_spikes } else { 0 };
            let adaptive_macs = if arm.adaptive {
                2 * t_steps as u64 * hidden as u64
            } else {
                0
            };
            let base_macs = t_steps as u64 * hidden as u64 // decay
                + adaptive_macs
                + t_steps as u64 * hidden as u64 // rate pooling
                + n_classes as u64 * hidden as u64; // linear readout
            let attn_macs = attn_cfg.map_or(0, |c| {
                let d = c.d_model as u64;
                let t = t_steps as u64;
                let qk = if c.variant.qk_norm { 2 * t * d } else { 0 };
                c.layers as u64 * (4 * t * d * d + 2 * t * t * d + qk) + n_classes as u64 * d
            });

            assert_eq!(
                ops.cell_updates,
                (t_steps * hidden) as u64,
                "arm {}",
                arm.label()
            );
            assert_eq!(ops.ac_ops, expected_ac, "ac_ops arm {}", arm.label());
            assert_eq!(
                ops.routing_events,
                expected_routing,
                "routing arm {}",
                arm.label()
            );
            assert_eq!(
                ops.mac_ops,
                base_macs + attn_macs,
                "mac_ops arm {}",
                arm.label()
            );
        }
    }
}
