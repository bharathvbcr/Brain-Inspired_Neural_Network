//! Continuous inhibitory interneuron competition with Vogels-Sprekeler iSTDP (Tier 2).
//!
//! Provides a deterministic population of PV+ inhibitory interneurons with
//! heterogeneous E→I and plastic I→E projections. When `eta_i == 0.0` (the
//! default from [`InhibitoryInterneuronArea::new`]), behavior is bit-identical
//! to the static interneuron area. Enabling Vogels-Sprekeler symmetric iSTDP
//! via [`InhibitoryInterneuronArea::with_istdp`] adapts I→E weights locally:
//!
//! ```text
//! Δw_ie = η_i · (pre_trace · (post_spike − ρ_0) + post_trace · pre_spike)
//! ```
//!
//! keeping weights non-negative (Dale's-law inhibitory magnitude) and updating
//! row-sum statistics cleanly.

/// Default iSTDP trace decay constant (steps/ticks).
pub const DEFAULT_TAU_ISTDP: f32 = 20.0;
/// Default maximum inhibitory-to-excitatory weight magnitude.
pub const DEFAULT_W_IE_MAX: f32 = 5.0;

/// Inhibitory interneuron area for soft, continuous, plastic E/I competition.
#[derive(Clone, Debug)]
pub struct InhibitoryInterneuronArea {
    pub n_excitatory: usize,
    pub n_inhibitory: usize,
    pub e_to_i_weight: f32,
    pub i_to_e_weight: f32,
    pub i_membranes: Vec<f32>,
    /// Row-major `n_inhibitory × n_excitatory` E→I projection (static).
    e_to_i_projection: Vec<f32>,
    /// Row-major `n_excitatory × n_inhibitory` plastic I→E projection (magnitudes `>= 0`).
    i_to_e_projection: Vec<f32>,
    /// Structural connectivity mask for `i_to_e_projection` (preserves heterogeneous receptive fields).
    i_to_e_mask: Vec<bool>,
    /// Initial mean row sum of `i_to_e_projection` used to preserve population-level gain scaling
    /// so plastic weight changes modulate effective inhibitory feedback instead of canceling out.
    initial_mean_i_to_e_row_sum: f32,
    /// Current mean row sum of `i_to_e_projection`, updated cleanly on every iSTDP step.
    mean_i_to_e_row_sum: f32,
    /// Per-interneuron E→I row sums, precomputed in [`Self::new`].
    e_to_i_row_sums: Vec<f32>,
    /// iSTDP learning rate `η_i` (`0.0` disables plasticity).
    pub eta_i: f32,
    /// Target postsynaptic activity / firing rate `ρ_0` for Vogels-Sprekeler iSTDP.
    pub rho0: f32,
    /// Eligibility trace decay time constant `τ_iSTDP`.
    pub tau_istdp: f32,
    /// Lower bound on I→E weight magnitude (Dale's law: `>= 0.0`).
    pub w_ie_min: f32,
    /// Upper bound on I→E weight magnitude.
    pub w_ie_max: f32,
    /// Presynaptic inhibitory activity traces (`len == n_inhibitory`).
    pre_traces: Vec<f32>,
    /// Postsynaptic excitatory activity traces (`len == n_excitatory`).
    post_traces: Vec<f32>,
}

impl InhibitoryInterneuronArea {
    pub fn new(
        n_excitatory: usize,
        n_inhibitory: usize,
        e_to_i_weight: f32,
        i_to_e_weight: f32,
    ) -> Self {
        assert!(n_excitatory >= 1);
        assert!(n_inhibitory >= 1);
        assert!(e_to_i_weight.is_finite() && e_to_i_weight >= 0.0);
        assert!(i_to_e_weight.is_finite() && i_to_e_weight >= 0.0);

        // Stable index-derived projections avoid hidden RNG state while still
        // giving each interneuron and principal cell a distinct receptive field.
        let mut e_to_i_projection = vec![0.0; n_inhibitory * n_excitatory];
        for inh in 0..n_inhibitory {
            for exc in 0..n_excitatory {
                let code = (exc
                    .wrapping_mul(31)
                    .wrapping_add(inh.wrapping_mul(17))
                    .wrapping_add(7))
                    % 11;
                if code < 7 {
                    e_to_i_projection[inh * n_excitatory + exc] = 0.75 + 0.125 * (code % 3) as f32;
                }
            }
            // Every inhibitory neuron must receive at least one principal cell.
            let anchor = inh % n_excitatory;
            e_to_i_projection[inh * n_excitatory + anchor] =
                e_to_i_projection[inh * n_excitatory + anchor].max(1.0);
        }

        let mut i_to_e_projection = vec![0.0; n_excitatory * n_inhibitory];
        let mut i_to_e_mask = vec![false; n_excitatory * n_inhibitory];
        let mut total_i_to_e = 0.0f32;
        for exc in 0..n_excitatory {
            for inh in 0..n_inhibitory {
                let code = (exc
                    .wrapping_mul(19)
                    .wrapping_add(inh.wrapping_mul(37))
                    .wrapping_add(3))
                    % 13;
                if code < 8 {
                    let weight = 0.7 + 0.1 * (code % 4) as f32;
                    let slot = exc * n_inhibitory + inh;
                    i_to_e_projection[slot] = weight;
                    i_to_e_mask[slot] = true;
                    total_i_to_e += weight;
                }
            }
            // Every excitatory cell must receive inhibition.
            let anchor = exc % n_inhibitory;
            let slot = exc * n_inhibitory + anchor;
            if i_to_e_projection[slot] == 0.0 {
                i_to_e_projection[slot] = 1.0;
                i_to_e_mask[slot] = true;
                total_i_to_e += 1.0;
            }
        }
        let mean_i_to_e_row_sum = (total_i_to_e / n_excitatory as f32).max(f32::EPSILON);

        // Same expression `compute_inhibition` used inline, evaluated once.
        let e_to_i_row_sums = (0..n_inhibitory)
            .map(|inh| {
                e_to_i_projection[inh * n_excitatory..(inh + 1) * n_excitatory]
                    .iter()
                    .sum::<f32>()
                    .max(f32::EPSILON)
            })
            .collect();

        Self {
            n_excitatory,
            n_inhibitory,
            e_to_i_weight,
            i_to_e_weight,
            i_membranes: vec![0.0; n_inhibitory],
            e_to_i_projection,
            i_to_e_projection,
            i_to_e_mask,
            initial_mean_i_to_e_row_sum: mean_i_to_e_row_sum,
            mean_i_to_e_row_sum,
            e_to_i_row_sums,
            eta_i: 0.0,
            rho0: 0.05,
            tau_istdp: DEFAULT_TAU_ISTDP,
            w_ie_min: 0.0,
            w_ie_max: DEFAULT_W_IE_MAX,
            pre_traces: vec![0.0; n_inhibitory],
            post_traces: vec![0.0; n_excitatory],
        }
    }

    /// Builder: enable Vogels-Sprekeler symmetric iSTDP on I→E weights.
    pub fn with_istdp(mut self, eta_i: f32, rho0: f32, tau_istdp: f32) -> Self {
        self.set_istdp(eta_i, rho0, tau_istdp);
        self
    }

    /// Configure Vogels-Sprekeler symmetric iSTDP parameters.
    pub fn set_istdp(&mut self, eta_i: f32, rho0: f32, tau_istdp: f32) {
        assert!(
            eta_i.is_finite() && eta_i >= 0.0,
            "eta_i must be finite and non-negative (got {eta_i})"
        );
        assert!(
            rho0.is_finite() && rho0 >= 0.0,
            "rho0 must be finite and non-negative (got {rho0})"
        );
        assert!(
            tau_istdp.is_finite() && tau_istdp > 0.0,
            "tau_istdp must be finite and positive (got {tau_istdp})"
        );
        self.eta_i = eta_i;
        self.rho0 = rho0;
        self.tau_istdp = tau_istdp;
    }

    /// Reset dynamic interneuron membranes and iSTDP traces while preserving learned I→E weights.
    pub fn reset_state(&mut self) {
        self.i_membranes.fill(0.0);
        self.pre_traces.fill(0.0);
        self.post_traces.fill(0.0);
    }

    /// Borrow the current row-major `n_excitatory × n_inhibitory` plastic I→E weights.
    #[inline]
    pub fn i_to_e_weights(&self) -> &[f32] {
        &self.i_to_e_projection
    }

    /// Current mean row sum of `i_to_e_projection`.
    #[inline]
    pub fn mean_i_to_e_row_sum(&self) -> f32 {
        self.mean_i_to_e_row_sum
    }

    /// Compute inhibitory feedback current for each excitatory cell given somatic voltages/rates.
    pub fn compute_inhibition(&mut self, e_activities: &[f32]) -> Vec<f32> {
        assert_eq!(e_activities.len(), self.n_excitatory);
        assert!(
            e_activities.iter().all(|x| x.is_finite() && *x >= 0.0),
            "excitatory activities must be finite and non-negative"
        );

        let population_ratio = self.n_excitatory as f32 / self.n_inhibitory as f32;
        for inh in 0..self.n_inhibitory {
            let row =
                &self.e_to_i_projection[inh * self.n_excitatory..(inh + 1) * self.n_excitatory];
            let row_sum = self.e_to_i_row_sums[inh];
            let receptive_activity = row
                .iter()
                .zip(e_activities)
                .map(|(weight, activity)| weight * activity)
                .sum::<f32>()
                / row_sum;
            let drive = receptive_activity * population_ratio * self.e_to_i_weight;
            self.i_membranes[inh] = 0.9 * self.i_membranes[inh] + drive;
        }

        let norm = self.initial_mean_i_to_e_row_sum;
        (0..self.n_excitatory)
            .map(|exc| {
                let row =
                    &self.i_to_e_projection[exc * self.n_inhibitory..(exc + 1) * self.n_inhibitory];
                let projected = row
                    .iter()
                    .zip(&self.i_membranes)
                    .map(|(weight, membrane)| weight * membrane)
                    .sum::<f32>();
                projected * self.i_to_e_weight / norm
            })
            .collect()
    }

    /// Apply one Vogels-Sprekeler symmetric iSTDP update step to plastic I→E weights:
    ///
    /// ```text
    /// Δw_ie = η_i · (pre_trace · (post_spike − ρ_0) + post_trace · pre_spike)
    /// ```
    ///
    /// Active weights are clamped to `[w_ie_min, w_ie_max]` (preserving Dale's-law
    /// non-negative inhibitory magnitudes) and `mean_i_to_e_row_sum` is recomputed.
    pub fn update_istdp(&mut self, pre_spikes: &[f32], post_spikes: &[f32], dt: f32) {
        assert_eq!(pre_spikes.len(), self.n_inhibitory);
        assert_eq!(post_spikes.len(), self.n_excitatory);
        assert!(dt.is_finite() && dt > 0.0, "dt must be finite and positive");
        if self.eta_i == 0.0 {
            return;
        }

        let decay = (-dt / self.tau_istdp).exp();
        for (trace, &spk) in self.pre_traces.iter_mut().zip(pre_spikes) {
            *trace = *trace * decay + spk;
        }
        for (trace, &spk) in self.post_traces.iter_mut().zip(post_spikes) {
            *trace = *trace * decay + spk;
        }

        let eta_i = self.eta_i;
        let rho0 = self.rho0;
        let w_min = self.w_ie_min;
        let w_max = self.w_ie_max;
        let mut total_i_to_e = 0.0f32;

        for exc in 0..self.n_excitatory {
            let post_s = post_spikes[exc];
            let post_t = self.post_traces[exc];
            let row_offset = exc * self.n_inhibitory;
            for inh in 0..self.n_inhibitory {
                let slot = row_offset + inh;
                if !self.i_to_e_mask[slot] {
                    continue;
                }
                let pre_s = pre_spikes[inh];
                let pre_t = self.pre_traces[inh];
                let delta_w = eta_i * (pre_t * (post_s - rho0) + post_t * pre_s);
                let next = (self.i_to_e_projection[slot] + delta_w).clamp(w_min, w_max);
                self.i_to_e_projection[slot] = next;
                total_i_to_e += next;
            }
        }

        self.mean_i_to_e_row_sum = (total_i_to_e / self.n_excitatory as f32).max(f32::EPSILON);
    }

    /// Strictly local, sorting-free E/I competition step.
    ///
    /// Computes inhibitory feedback currents, evaluates net excitatory drive
    /// `net[e] = e_activities[e] - inhibition[e]`, selects excitatory indices
    /// crossing `e_threshold`, and applies Vogels-Sprekeler iSTDP when `train`
    /// is true and `eta_i > 0.0`.
    ///
    /// Returns `(net_drive, active_indices)`.
    pub fn compete_local(
        &mut self,
        e_activities: &[f32],
        e_threshold: f32,
        i_threshold: f32,
        train: bool,
    ) -> (Vec<f32>, Vec<usize>) {
        let inhibition = self.compute_inhibition(e_activities);
        let mut net = Vec::with_capacity(self.n_excitatory);
        let mut active = Vec::new();
        let mut post_spikes = vec![0.0f32; self.n_excitatory];
        for (idx, (&exc_v, &inh_v)) in e_activities.iter().zip(&inhibition).enumerate() {
            let drive = exc_v - inh_v;
            net.push(drive);
            if drive >= e_threshold {
                active.push(idx);
                post_spikes[idx] = 1.0;
            }
        }
        if train && self.eta_i > 0.0 {
            let pre_spikes: Vec<f32> = self
                .i_membranes
                .iter()
                .map(|&m| if m >= i_threshold { 1.0 } else { 0.0 })
                .collect();
            self.update_istdp(&pre_spikes, &post_spikes, 1.0);
        }
        (net, active)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inhibitory_area_computes_graded_inhibition() {
        let mut area = InhibitoryInterneuronArea::new(10, 2, 0.5, 0.8);
        let e_acts = vec![1.0; 10];
        let inh1 = area.compute_inhibition(&e_acts);
        let inh2 = area.compute_inhibition(&e_acts);
        assert_eq!(inh1.len(), 10);
        assert!(
            inh2[0] > inh1[0],
            "inhibition should integrate over time with persistent excitation"
        );
    }

    #[test]
    fn heterogeneous_drive_produces_cell_specific_inhibition() {
        let mut area = InhibitoryInterneuronArea::new(32, 8, 0.5, 0.8);
        let mut activities = vec![0.05; 32];
        activities[3] = 2.0;
        activities[19] = 1.5;
        let inhibition = area.compute_inhibition(&activities);
        let lo = inhibition.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = inhibition.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            hi - lo > 1e-4,
            "cell-specific projections must not collapse to broadcast inhibition"
        );
    }

    #[test]
    fn inhibitory_projection_is_deterministic() {
        let activities = vec![0.25; 24];
        let mut a = InhibitoryInterneuronArea::new(24, 6, 0.5, 0.8);
        let mut b = InhibitoryInterneuronArea::new(24, 6, 0.5, 0.8);
        assert_eq!(
            a.compute_inhibition(&activities),
            b.compute_inhibition(&activities)
        );
    }

    #[test]
    fn vogels_sprekeler_istdp_regulates_post_rate_toward_rho0_and_stays_non_negative() {
        let n_exc = 32;
        let n_inh = 8;
        let rho0 = 0.10;
        let mut area =
            InhibitoryInterneuronArea::new(n_exc, n_inh, 0.12, 0.15).with_istdp(0.02, rho0, 10.0);

        // Start with strong excitatory drive that initially activates nearly all cells.
        let drive: Vec<f32> = (0..n_exc)
            .map(|i| 1.2 + 0.4 * ((i % 5) as f32 / 4.0))
            .collect();
        let (_, initial_active) = area.compete_local(&drive, 0.5, 0.05, false);
        let initial_rate = initial_active.len() as f32 / n_exc as f32;
        assert!(
            initial_rate > 0.5,
            "initial unadapted drive should over-activate population (got {initial_rate})"
        );
        let initial_mean_row = area.mean_i_to_e_row_sum();

        let mut tail_rates = Vec::new();
        for step in 0..200 {
            let (_, active) = area.compete_local(&drive, 0.5, 0.05, true);
            if step >= 150 {
                tail_rates.push(active.len() as f32 / n_exc as f32);
            }
        }
        let mean_tail_rate = tail_rates.iter().sum::<f32>() / tail_rates.len() as f32;
        assert!(
            mean_tail_rate < initial_rate * 0.5,
            "iSTDP must curb over-excitation toward rho0={rho0}: initial={initial_rate}, tail={mean_tail_rate}"
        );
        assert!(
            area.mean_i_to_e_row_sum() > initial_mean_row,
            "iSTDP should strengthen I->E weights under over-excitation"
        );
        assert!(
            area.i_to_e_weights()
                .iter()
                .all(|&w| w.is_finite() && w >= 0.0),
            "all plastic I->E weights must remain finite and non-negative (Dale's law)"
        );
    }

    #[test]
    fn istdp_replay_is_bit_deterministic() {
        let drive: Vec<f32> = (0..16).map(|i| 0.3 + 0.1 * (i % 4) as f32).collect();
        let mut a = InhibitoryInterneuronArea::new(16, 4, 0.5, 0.8).with_istdp(0.015, 0.08, 15.0);
        let mut b = InhibitoryInterneuronArea::new(16, 4, 0.5, 0.8).with_istdp(0.015, 0.08, 15.0);
        for _ in 0..40 {
            let (na, aa) = a.compete_local(&drive, 0.2, 0.05, true);
            let (nb, ab) = b.compete_local(&drive, 0.2, 0.05, true);
            assert_eq!(aa, ab);
            assert_eq!(na, nb);
        }
        assert_eq!(a.i_to_e_weights(), b.i_to_e_weights());
        assert_eq!(
            a.mean_i_to_e_row_sum().to_bits(),
            b.mean_i_to_e_row_sum().to_bits()
        );
    }
}
