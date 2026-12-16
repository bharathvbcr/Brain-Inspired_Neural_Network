//! Matched one-hidden-layer SHD BPTT reference.
//!
//! This module is deliberately independent of the legacy SHD ceiling. It uses
//! physical-time leak scaling, detached reset, a masked mean-rate readout, and
//! exposes exact gradients so a second backend can be checked before accuracy
//! is interpreted.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const MATCHED_WEIGHTS_MAGIC: &[u8; 8] = b"SHDWGT1\0";
pub const MATCHED_ORDER_MAGIC: &[u8; 8] = b"SHDORD1\0";
pub const MATCHED_THRESHOLD: f32 = 1.0;
pub const MATCHED_SURROGATE_ALPHA: f32 = 5.0;
pub const MATCHED_PHYSICAL_TAU_MS: f32 = 10.05;
pub const MATCHED_ADAM_BETA1: f32 = 0.9;
pub const MATCHED_ADAM_BETA2: f32 = 0.999;
pub const MATCHED_ADAM_EPS: f32 = 1e-8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchedTrainSpec {
    pub hidden: usize,
    pub n_classes: usize,
    pub batch_size: usize,
    pub epochs: usize,
    pub base_lr: f32,
    pub max_lr: f32,
    pub weight_decay: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatchedShdSample {
    pub label: u32,
    pub frames: Vec<Vec<(usize, f32)>>,
    pub n_inputs: usize,
    pub dt_ms: f32,
    /// Order in which the hidden timesteps are presented to the **read-out**.
    ///
    /// `None` — the value every path but `hidden-shuffled` produces — is the
    /// identity, and every downstream call is the one that existed before this
    /// field. `Some(p)` means the read-out is shown hidden state `p[t]` at
    /// stream position `t`.
    ///
    /// It lives on the sample rather than being drawn in the forward pass for
    /// the same reason the dropout mask does: drawn per forward it would be
    /// re-randomised on every epoch and become noise rather than a fixed
    /// impoverishment. `crate::shd_temporal::apply_temporal` sets it once, from
    /// the manipulation seed, before the first epoch.
    ///
    /// The **spiking dynamics never read it.** It is applied strictly after the
    /// membrane loop has produced the full spike train, so the substrate is
    /// bit-identical to its intact twin and the only thing the manipulation can
    /// move is what the read-out extracts from order.
    pub hidden_time_permutation: Option<Vec<usize>>,
}

impl MatchedShdSample {
    /// A sample with no read-out permutation: the shape every framing path
    /// produces.
    ///
    /// Constructor rather than `..Default::default()` so that adding a field
    /// here keeps failing to compile at the sites that build a sample by hand,
    /// which is the only reason those sites got reviewed when this one was
    /// added.
    pub fn new(label: u32, frames: Vec<Vec<(usize, f32)>>, n_inputs: usize, dt_ms: f32) -> Self {
        Self {
            label,
            frames,
            n_inputs,
            dt_ms,
            hidden_time_permutation: None,
        }
    }
}

impl MatchedTrainSpec {
    pub fn calibration(hidden: usize, epochs: usize) -> Self {
        Self {
            hidden,
            n_classes: 20,
            batch_size: 256,
            epochs,
            base_lr: 1e-3,
            max_lr: 5e-3,
            weight_decay: 1e-5,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatchedWeights {
    pub n_inputs: usize,
    pub hidden: usize,
    pub n_classes: usize,
    /// `[hidden, n_inputs]`.
    pub w_in: Vec<f32>,
    /// `[n_classes, hidden]`.
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
}

impl crate::ParameterCount for MatchedWeights {
    fn n_params(&self) -> usize {
        self.w_in.len() + self.w_out.len() + self.b_out.len()
    }
}

impl MatchedWeights {
    pub fn deterministic(n_inputs: usize, hidden: usize, n_classes: usize, seed: u64) -> Self {
        let mut rng = PortableRng::new(seed);
        let in_limit = (6.0_f32 / (n_inputs + hidden) as f32).sqrt();
        let out_limit = (6.0_f32 / (hidden + n_classes) as f32).sqrt();
        let w_in = (0..hidden * n_inputs)
            .map(|_| rng.uniform(-in_limit, in_limit))
            .collect();
        let w_out = (0..n_classes * hidden)
            .map(|_| rng.uniform(-out_limit, out_limit))
            .collect();
        Self {
            n_inputs,
            hidden,
            n_classes,
            w_in,
            w_out,
            b_out: vec![0.0; n_classes],
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let file = File::create(path).map_err(|error| error.to_string())?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(MATCHED_WEIGHTS_MAGIC)
            .map_err(|error| error.to_string())?;
        for value in [self.n_inputs, self.hidden, self.n_classes] {
            write_u32(&mut writer, value as u32)?;
        }
        for &value in self
            .w_in
            .iter()
            .chain(self.w_out.iter())
            .chain(self.b_out.iter())
        {
            writer
                .write_all(&value.to_bits().to_le_bytes())
                .map_err(|error| error.to_string())?;
        }
        writer.flush().map_err(|error| error.to_string())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let mut reader = BufReader::new(File::open(path).map_err(|error| error.to_string())?);
        let mut magic = [0_u8; 8];
        reader
            .read_exact(&mut magic)
            .map_err(|error| error.to_string())?;
        if &magic != MATCHED_WEIGHTS_MAGIC {
            return Err(format!("bad matched-weight magic in {}", path.display()));
        }
        let n_inputs = read_u32(&mut reader)? as usize;
        let hidden = read_u32(&mut reader)? as usize;
        let n_classes = read_u32(&mut reader)? as usize;
        let w_in = read_f32_vec(&mut reader, n_inputs * hidden)?;
        let w_out = read_f32_vec(&mut reader, hidden * n_classes)?;
        let b_out = read_f32_vec(&mut reader, n_classes)?;
        Ok(Self {
            n_inputs,
            hidden,
            n_classes,
            w_in,
            w_out,
            b_out,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatchedGradient {
    pub w_in: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
}

impl MatchedGradient {
    pub fn zeros_like(weights: &MatchedWeights) -> Self {
        Self {
            w_in: vec![0.0; weights.w_in.len()],
            w_out: vec![0.0; weights.w_out.len()],
            b_out: vec![0.0; weights.b_out.len()],
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        add_vec(&mut self.w_in, &other.w_in);
        add_vec(&mut self.w_out, &other.w_out);
        add_vec(&mut self.b_out, &other.b_out);
    }

    pub fn scale(&mut self, factor: f32) {
        for value in self
            .w_in
            .iter_mut()
            .chain(self.w_out.iter_mut())
            .chain(self.b_out.iter_mut())
        {
            *value *= factor;
        }
    }

    /// L2 norm, with an f64 fallback used **only** when the f32 accumulation
    /// overflows.
    ///
    /// # Why the fallback is conditional
    ///
    /// The f32 sum of squares overflows well before the norm itself does: a
    /// gradient whose true norm is `1e20` — perfectly representable in f32,
    /// whose max is ~3.4e38 — has a sum of squares of `1e40`, which is not. So
    /// the naive version returned `inf` for norms that f32 can hold, and the
    /// per-entry `all_finite` check never caught it because every individual
    /// entry was finite. `rec+alif` at h512 hit this on 420 of 640 optimizer
    /// steps; see `MEASUREMENT_2026-08-03_RECURRENT_ARM_STABILITY.md` §3.6.
    ///
    /// Accumulating in f64 unconditionally would be the tidier fix and is
    /// **deliberately not what this does**. Different summation order and
    /// precision would move `mean_gradient_norm` in the last ulp for the 216
    /// recorded `ff+fixed` cells, breaking Gate F — a change to a registered
    /// result, not a bug fix. Gating the fallback on `!is_finite()` keeps every
    /// value that f32 could already represent **bit-identical**, and only
    /// replaces the ones that were `inf`, which were wrong anyway.
    ///
    /// A norm genuinely above `f32::MAX` still returns infinity, correctly.
    pub fn l2_norm(&self) -> f32 {
        let sum = self
            .w_in
            .iter()
            .chain(self.w_out.iter())
            .chain(self.b_out.iter())
            .map(|value| value * value)
            .sum::<f32>();
        if sum.is_finite() {
            return sum.sqrt();
        }
        let wide: f64 = self
            .w_in
            .iter()
            .chain(self.w_out.iter())
            .chain(self.b_out.iter())
            .map(|value| {
                let value = f64::from(*value);
                value * value
            })
            .sum();
        wide.sqrt() as f32
    }

    pub fn all_finite(&self) -> bool {
        all_finite_slice(&self.w_in)
            && all_finite_slice(&self.w_out)
            && all_finite_slice(&self.b_out)
    }
}

/// `values.iter().all(|value| value.is_finite())`.
///
/// The per-sample gradient finiteness check runs on the main thread over every
/// entry (358k at h512) between two parallel phases, and the early-exit
/// iterator compiled to one exponent test per element. Testing sixteen entries
/// with a non-short-circuiting OR gives LLVM a loop it vectorises; the answer
/// is the same boolean for every input, NaN and infinities included.
pub(crate) fn all_finite_slice(values: &[f32]) -> bool {
    let (blocks, remainder) = values.as_chunks::<16>();
    for block in blocks {
        let mut any_non_finite = false;
        for value in block {
            any_non_finite |= !value.is_finite();
        }
        if any_non_finite {
            return false;
        }
    }
    remainder.iter().all(|value| value.is_finite())
}

#[cfg(test)]
mod finite_scan {
    use super::all_finite_slice;

    /// A single non-finite entry anywhere - first, last, inside a 16-block, in
    /// the remainder, in a block boundary neighbour - must be found, for each
    /// kind (NaN with either sign, both infinities); and a slice of extreme but
    /// finite values must pass. Compared against the iterator it replaces.
    #[test]
    fn matches_the_iterator_at_every_length_and_position() {
        let finite_extremes = [
            0.0,
            -0.0,
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(0x007f_ffff),
            1.0,
        ];
        let poison = [
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7f80_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for length in 0..=70 {
            let clean: Vec<f32> = (0..length)
                .map(|i| finite_extremes[i % finite_extremes.len()])
                .collect();
            assert!(all_finite_slice(&clean), "clean length {length}");
            for position in 0..length {
                for &bad in &poison {
                    let mut dirty = clean.clone();
                    dirty[position] = bad;
                    let want = dirty.iter().all(|value| value.is_finite());
                    assert!(!want);
                    assert_eq!(
                        all_finite_slice(&dirty),
                        want,
                        "length {length} position {position} value {:#010x}",
                        bad.to_bits()
                    );
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatchedForward {
    pub membrane: Vec<f32>,
    pub spikes: Vec<f32>,
    pub rates: Vec<f32>,
    pub logits: Vec<f32>,
    pub loss: f32,
    pub prediction: usize,
}

pub fn surrogate_derivative(u_minus_threshold: f32) -> f32 {
    let scaled = std::f32::consts::FRAC_PI_2 * MATCHED_SURROGATE_ALPHA * u_minus_threshold;
    (MATCHED_SURROGATE_ALPHA * 0.5) / (1.0 + scaled * scaled)
}

/// [`surrogate_derivative`] with the gain constant scaled.
///
/// `alpha = MATCHED_SURROGATE_ALPHA * scale`, so the peak derivative at
/// threshold is `alpha / 2`. **`scale == 1.0` is bit-identical to
/// [`surrogate_derivative`]** — same expression, same operand order, and `5.0 *
/// 1.0` is exact — which is what keeps the 216 recorded cells reproducible.
///
/// Exposed because the peak gain is the dominant per-timestep term in the
/// compounded recurrent backward: at the registered `alpha = 5.0` it is 2.5,
/// and a per-step gain above 1 against a recurrent block with spectral radius
/// near 1 is sufficient on its own to overflow f32 over several hundred
/// timesteps. Registered in
/// `results/AMENDMENT_2026-08-05_SURROGATE_GAIN_FOR_RECURRENT.md`, which also
/// records why a gradient computed at a different scale is **not comparable**
/// to the recorded cells.
pub fn surrogate_derivative_scaled(u_minus_threshold: f32, scale: f32) -> f32 {
    let alpha = MATCHED_SURROGATE_ALPHA * scale;
    let scaled = std::f32::consts::FRAC_PI_2 * alpha * u_minus_threshold;
    (alpha * 0.5) / (1.0 + scaled * scaled)
}

#[cfg(test)]
mod surrogate_scale_shape {
    use super::*;

    /// The scale trades peak height for width at a FIXED integral.
    ///
    /// `AMENDMENT_2026-08-26_SURROGATE_SCALE_IS_THE_WRONG_LEVER_FOR_A_FEEDFORWARD_ARM.md`
    /// rests on this, and it was a claim in prose until it was a test. Lowering
    /// the scale does **not** reduce total gradient mass -- it lowers the
    /// per-unit peak and broadens the band of units receiving any gradient, so
    /// on a wide feed-forward layer it can raise the summed norm rather than
    /// lower it. That is the opposite of what
    /// `PREREG_2026-08-25_THE_H1024_COLLAPSE.md` §3 assumed when it called this
    /// the lever that "reduces gradient magnitude at source".
    #[test]
    fn lowering_the_scale_trades_height_for_width_at_constant_area() {
        fn area(scale: f32) -> f64 {
            // Wide window, fine step: the tails are heavy (Lorentzian), so a
            // narrow window would report the area shrinking with scale, which
            // is the exact error this test exists to refute.
            let (n, l) = (2_000_001, 400.0f64);
            let step = 2.0 * l / (n - 1) as f64;
            (0..n)
                .map(|i| {
                    let u = -l + step * i as f64;
                    surrogate_derivative_scaled(u as f32, scale) as f64
                })
                .sum::<f64>()
                * step
        }
        let mut previous_peak = f32::INFINITY;
        for scale in [1.0f32, 0.5, 0.4, 0.25] {
            let peak = surrogate_derivative_scaled(0.0, scale);
            assert!(peak < previous_peak, "peak gain must fall with the scale");
            previous_peak = peak;
            assert!(
                (area(scale) - 1.0).abs() < 0.02,
                "scale {scale} moved the area to {}; the parameter is supposed to \
                 reshape the surrogate, not add or remove gradient mass",
                area(scale)
            );
        }
        // The rung wave 13 found is exactly where the per-step gain reaches 1,
        // which is why it stabilises a RECURRENT arm and implies nothing about
        // a feed-forward one.
        assert!(
            (surrogate_derivative_scaled(0.0, 0.4) - 1.0).abs() < 1e-6,
            "scale 0.4 is no longer the unit-gain rung; wave 13's rationale and \
             the 2026-08-26 amendment both cite it as such"
        );
    }
}

pub fn loss_and_gradient(
    weights: &MatchedWeights,
    sample: &MatchedShdSample,
) -> Result<(MatchedForward, MatchedGradient), String> {
    if sample.n_inputs != weights.n_inputs {
        return Err("sample/model input mismatch".into());
    }
    if sample.label as usize >= weights.n_classes || sample.frames.is_empty() {
        return Err("invalid label or empty framed sample".into());
    }
    let t_steps = sample.frames.len();
    let hidden = weights.hidden;
    let alpha = (-sample.dt_ms / MATCHED_PHYSICAL_TAU_MS).exp();
    let mut membrane = vec![0.0_f32; t_steps * hidden];
    let mut spikes = vec![0.0_f32; t_steps * hidden];
    let mut previous_u = vec![0.0_f32; hidden];
    let mut previous_s = vec![0.0_f32; hidden];

    for (t, frame) in sample.frames.iter().enumerate() {
        for h in 0..hidden {
            let mut current = alpha * previous_u[h] * (1.0 - previous_s[h]);
            let row = h * weights.n_inputs;
            for &(channel, count) in frame {
                current += weights.w_in[row + channel] * count;
            }
            let spike = f32::from(current >= MATCHED_THRESHOLD);
            membrane[t * hidden + h] = current;
            spikes[t * hidden + h] = spike;
            previous_u[h] = current;
            previous_s[h] = spike;
        }
    }

    let inv_t = 1.0 / t_steps as f32;
    let mut rates = vec![0.0_f32; hidden];
    for t in 0..t_steps {
        for h in 0..hidden {
            rates[h] += spikes[t * hidden + h] * inv_t;
        }
    }
    let mut logits = weights.b_out.clone();
    for (class, logit) in logits.iter_mut().enumerate() {
        let row = class * hidden;
        for (h, rate) in rates.iter().enumerate() {
            *logit += weights.w_out[row + h] * rate;
        }
    }
    let prediction = argmax(&logits);
    let mut probabilities = softmax(&logits);
    let loss = -probabilities[sample.label as usize].max(1e-30).ln();
    probabilities[sample.label as usize] -= 1.0;

    let mut gradient = MatchedGradient::zeros_like(weights);
    gradient.b_out.copy_from_slice(&probabilities);
    let mut direct_spike = vec![0.0_f32; hidden];
    for (class, probability) in probabilities.iter().copied().enumerate() {
        let row = class * hidden;
        for h in 0..hidden {
            gradient.w_out[row + h] = probability * rates[h];
            direct_spike[h] += weights.w_out[row + h] * probability * inv_t;
        }
    }

    let mut du_next = vec![0.0_f32; hidden];
    for t in (0..t_steps).rev() {
        let frame = &sample.frames[t];
        for h in 0..hidden {
            let index = t * hidden + h;
            let du = direct_spike[h] * surrogate_derivative(membrane[index] - MATCHED_THRESHOLD)
                + alpha * (1.0 - spikes[index]) * du_next[h];
            let row = h * weights.n_inputs;
            for &(channel, count) in frame {
                gradient.w_in[row + channel] += du * count;
            }
            du_next[h] = du;
        }
    }

    Ok((
        MatchedForward {
            membrane,
            spikes,
            rates,
            logits,
            loss,
            prediction,
        },
        gradient,
    ))
}

/// Adam for the matched SHD reference.
///
/// Weight decay is coupled L2: `update_slice` feeds
/// `gradient + weight_decay * weight` into the moments. Output bias is called
/// with weight decay 0. This is not AdamW. The same rule is copied in
/// `ArmAdam` and in `scripts/shd_calibration/model.py::Adam`. Those copies are
/// not byte-identical, so they stay separate: recorded goldens depend on each
/// one.
#[derive(Clone, Debug)]
pub struct MatchedAdam {
    mw_in: Vec<f32>,
    vw_in: Vec<f32>,
    mw_out: Vec<f32>,
    vw_out: Vec<f32>,
    mb_out: Vec<f32>,
    vb_out: Vec<f32>,
    step: usize,
}

impl MatchedAdam {
    pub fn new(weights: &MatchedWeights) -> Self {
        Self {
            mw_in: vec![0.0; weights.w_in.len()],
            vw_in: vec![0.0; weights.w_in.len()],
            mw_out: vec![0.0; weights.w_out.len()],
            vw_out: vec![0.0; weights.w_out.len()],
            mb_out: vec![0.0; weights.b_out.len()],
            vb_out: vec![0.0; weights.b_out.len()],
            step: 0,
        }
    }

    pub fn update(
        &mut self,
        weights: &mut MatchedWeights,
        gradient: &MatchedGradient,
        lr: f32,
        weight_decay: f32,
    ) -> f32 {
        self.step += 1;
        let correction1 = 1.0 - MATCHED_ADAM_BETA1.powi(self.step as i32);
        let correction2 = 1.0 - MATCHED_ADAM_BETA2.powi(self.step as i32);
        let mut squared_step = 0.0_f64;
        let mut n_step = 0usize;
        update_slice(
            &mut weights.w_in,
            &gradient.w_in,
            &mut self.mw_in,
            &mut self.vw_in,
            lr,
            weight_decay,
            correction1,
            correction2,
            &mut squared_step,
            &mut n_step,
        );
        update_slice(
            &mut weights.w_out,
            &gradient.w_out,
            &mut self.mw_out,
            &mut self.vw_out,
            lr,
            weight_decay,
            correction1,
            correction2,
            &mut squared_step,
            &mut n_step,
        );
        update_slice(
            &mut weights.b_out,
            &gradient.b_out,
            &mut self.mb_out,
            &mut self.vb_out,
            lr,
            0.0,
            correction1,
            correction2,
            &mut squared_step,
            &mut n_step,
        );
        (squared_step / n_step.max(1) as f64).sqrt() as f32
    }
}

#[allow(clippy::too_many_arguments)]
fn update_slice(
    weights: &mut [f32],
    gradients: &[f32],
    first: &mut [f32],
    second: &mut [f32],
    lr: f32,
    weight_decay: f32,
    correction1: f32,
    correction2: f32,
    squared_step: &mut f64,
    n_step: &mut usize,
) {
    for index in 0..weights.len() {
        let gradient = gradients[index] + weight_decay * weights[index];
        first[index] = MATCHED_ADAM_BETA1 * first[index] + (1.0 - MATCHED_ADAM_BETA1) * gradient;
        second[index] =
            MATCHED_ADAM_BETA2 * second[index] + (1.0 - MATCHED_ADAM_BETA2) * gradient * gradient;
        let update = lr * (first[index] / correction1)
            / ((second[index] / correction2).sqrt() + MATCHED_ADAM_EPS);
        weights[index] -= update;
        *squared_step += f64::from(update) * f64::from(update);
        *n_step += 1;
    }
}

pub fn one_cycle_lr(step: usize, total_steps: usize, base_lr: f32, max_lr: f32) -> f32 {
    if total_steps <= 1 {
        return base_lr;
    }
    let progress = step as f32 / (total_steps - 1) as f32;
    if progress <= 0.3 {
        base_lr + (max_lr - base_lr) * (progress / 0.3)
    } else {
        let final_lr = base_lr / 100.0;
        max_lr - (max_lr - final_lr) * ((progress - 0.3) / 0.7)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortableRng(u64);

impl PortableRng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value >> 12;
        value ^= value << 25;
        value ^= value >> 27;
        self.0 = value;
        value.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn uniform(&mut self, low: f32, high: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1_u32 << 24) as f32;
        low + (high - low) * unit
    }

    pub fn shuffle(&mut self, values: &mut [usize]) {
        for index in (1..values.len()).rev() {
            let other = self.next_u64() as usize % (index + 1);
            values.swap(index, other);
        }
    }
}

pub fn save_epoch_orders(path: &Path, orders: &[Vec<usize>]) -> Result<(), String> {
    let n_items = orders.first().map_or(0, Vec::len);
    if orders.iter().any(|order| order.len() != n_items) {
        return Err("inconsistent epoch order lengths".into());
    }
    let mut writer = BufWriter::new(File::create(path).map_err(|error| error.to_string())?);
    writer
        .write_all(MATCHED_ORDER_MAGIC)
        .map_err(|error| error.to_string())?;
    write_u32(&mut writer, orders.len() as u32)?;
    write_u32(&mut writer, n_items as u32)?;
    for order in orders {
        for &index in order {
            write_u32(&mut writer, index as u32)?;
        }
    }
    writer.flush().map_err(|error| error.to_string())
}

pub fn load_epoch_orders(path: &Path) -> Result<Vec<Vec<usize>>, String> {
    let mut reader = BufReader::new(File::open(path).map_err(|error| error.to_string())?);
    let mut magic = [0_u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|error| error.to_string())?;
    if &magic != MATCHED_ORDER_MAGIC {
        return Err(format!("bad epoch-order magic in {}", path.display()));
    }
    let n_epochs = read_u32(&mut reader)? as usize;
    let n_items = read_u32(&mut reader)? as usize;
    let mut orders = Vec::with_capacity(n_epochs);
    for _ in 0..n_epochs {
        let mut order = Vec::with_capacity(n_items);
        for _ in 0..n_items {
            order.push(read_u32(&mut reader)? as usize);
        }
        orders.push(order);
    }
    Ok(orders)
}

fn add_vec(target: &mut [f32], source: &[f32]) {
    for (target, source) in target.iter_mut().zip(source) {
        *target += *source;
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut values: Vec<f32> = logits.iter().map(|value| (value - max).exp()).collect();
    let sum: f32 = values.iter().sum();
    for value in &mut values {
        *value /= sum;
    }
    values
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map_or(0, |(index, _)| index)
}

fn write_u32(writer: &mut impl Write, value: u32) -> Result<(), String> {
    writer
        .write_all(&value.to_le_bytes())
        .map_err(|error| error.to_string())
}

fn read_u32(reader: &mut impl Read) -> Result<u32, String> {
    let mut bytes = [0_u8; 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| error.to_string())?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_f32_vec(reader: &mut impl Read, len: usize) -> Result<Vec<f32>, String> {
    (0..len)
        .map(|_| {
            let mut bytes = [0_u8; 4];
            reader
                .read_exact(&mut bytes)
                .map_err(|error| error.to_string())?;
            Ok(f32::from_bits(u32::from_le_bytes(bytes)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> MatchedShdSample {
        MatchedShdSample {
            label: 1,
            frames: vec![vec![(0, 1.0)], vec![(1, 1.0)]],
            n_inputs: 700,
            dt_ms: 10.0,
            hidden_time_permutation: None,
        }
    }

    #[test]
    fn rate_readout_is_normalized_by_valid_steps() {
        let mut weights = MatchedWeights::deterministic(700, 3, 20, 7);
        weights.w_in.fill(0.0);
        weights.w_in[0] = 2.0;
        weights.w_out.fill(0.0);
        weights.w_out[0] = 1.0;
        let (forward, _) = loss_and_gradient(&weights, &sample()).unwrap();
        assert_eq!(forward.rates[0], 0.5);
    }

    #[test]
    fn gradients_and_adam_update_are_finite() {
        let mut weights = MatchedWeights::deterministic(700, 4, 20, 11);
        let (_, gradient) = loss_and_gradient(&weights, &sample()).unwrap();
        assert!(gradient.all_finite());
        let mut adam = MatchedAdam::new(&weights);
        let step = adam.update(&mut weights, &gradient, 1e-3, 1e-5);
        assert!(step.is_finite() && step > 0.0);
    }

    #[test]
    fn readout_gradient_matches_finite_difference() {
        let weights = MatchedWeights::deterministic(700, 3, 20, 13);
        let (_, gradient) = loss_and_gradient(&weights, &sample()).unwrap();
        let index = 2;
        let epsilon = 1e-3;
        let mut plus = weights.clone();
        let mut minus = weights.clone();
        plus.w_out[index] += epsilon;
        minus.w_out[index] -= epsilon;
        let plus_loss = loss_and_gradient(&plus, &sample()).unwrap().0.loss;
        let minus_loss = loss_and_gradient(&minus, &sample()).unwrap().0.loss;
        let numerical = (plus_loss - minus_loss) / (2.0 * epsilon);
        assert!((gradient.w_out[index] - numerical).abs() < 1e-4);
    }

    #[test]
    fn weight_and_order_serialization_roundtrip() {
        let root = std::env::temp_dir().join(format!("shd_matched_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let weights = MatchedWeights::deterministic(7, 3, 2, 17);
        let weights_path = root.join("init.bin");
        weights.save(&weights_path).unwrap();
        assert_eq!(weights, MatchedWeights::load(&weights_path).unwrap());
        let orders = vec![vec![2, 0, 1], vec![1, 2, 0]];
        let order_path = root.join("orders.bin");
        save_epoch_orders(&order_path, &orders).unwrap();
        assert_eq!(orders, load_epoch_orders(&order_path).unwrap());
        let _ = std::fs::remove_dir_all(root);
    }
}
