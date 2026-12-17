//! Shared encoded input contract (`InputEncodingSpec` + `EncodedTrial`).
//!
//! Unifies spike encoding across C1, C2, and neuromorphic SHD benchmarks so
//! local spiking arms and dense gradient/replay baselines consume the exact
//! same quantized information, while always exposing measured `info_loss()`.
//!
//! # GC4
//! All wrapped encoders remain fixed (no `train` / `fit` methods).

use binn_core::Tick;

use crate::encoder::{CellId, Encoder, LatencyEncoder, PopulationEncoder, Sample, SpikeEvent};
use crate::shd_contract::{FrequencyGeometry, ShdEventContract, ShdEventSample};

/// Declarative, hashable specification of a fixed input encoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputEncodingSpec {
    /// Per-frame latency code (`LatencyEncoder`).
    Latency {
        n_features: usize,
        max_delay: Tick,
        cell_offset: CellId,
    },
    /// Per-frame population code (`PopulationEncoder`).
    Population {
        n_features: usize,
        cells_per_feature: usize,
        radius: usize,
        cell_offset: CellId,
    },
    /// Passthrough `SHDEVT1` spike stream quantized to contract ticks.
    ShdPassthrough {
        contract: ShdEventContract,
        geometry: FrequencyGeometry,
    },
}

impl InputEncodingSpec {
    /// Construct a latency encoding specification.
    #[inline]
    pub fn latency(n_features: usize, max_delay: Tick, cell_offset: CellId) -> Self {
        assert!(n_features > 0, "latency encoding requires n_features > 0");
        assert!(max_delay > 0, "latency encoding requires max_delay > 0");
        Self::Latency {
            n_features,
            max_delay,
            cell_offset,
        }
    }

    /// Construct a population encoding specification.
    #[inline]
    pub fn population(
        n_features: usize,
        cells_per_feature: usize,
        radius: usize,
        cell_offset: CellId,
    ) -> Self {
        assert!(
            n_features > 0,
            "population encoding requires n_features > 0"
        );
        assert!(
            cells_per_feature > 0,
            "population encoding requires cells_per_feature > 0"
        );
        Self::Population {
            n_features,
            cells_per_feature,
            radius,
            cell_offset,
        }
    }

    /// Construct a passthrough `SHDEVT1` spike-stream specification.
    #[inline]
    pub fn shd_passthrough(contract: ShdEventContract, geometry: FrequencyGeometry) -> Self {
        Self::ShdPassthrough { contract, geometry }
    }

    /// Short machine-readable encoder kind label for structured reports.
    #[inline]
    pub fn kind_label(self) -> &'static str {
        match self {
            Self::Latency { .. } => "latency",
            Self::Population { .. } => "population",
            Self::ShdPassthrough { .. } => "shd-passthrough",
        }
    }

    /// Detailed descriptor string including geometry/quantization knobs.
    pub fn descriptor(self) -> String {
        match self {
            Self::Latency {
                n_features,
                max_delay,
                cell_offset,
            } => format!("latency(n={n_features},max_delay={max_delay},offset={cell_offset})"),
            Self::Population {
                n_features,
                cells_per_feature,
                radius,
                cell_offset,
            } => format!(
                "population(n={n_features},cpf={cells_per_feature},r={radius},offset={cell_offset})"
            ),
            Self::ShdPassthrough { contract, geometry } => {
                format!("shd-passthrough({},{})", contract.id(), geometry.id())
            }
        }
    }

    /// Feature count per frame (after any channel mapping).
    #[inline]
    pub fn n_features(self) -> usize {
        match self {
            Self::Latency { n_features, .. } | Self::Population { n_features, .. } => n_features,
            Self::ShdPassthrough { geometry, .. } => geometry.n_inputs(),
        }
    }

    /// Number of input cells required in `binn_engine::Engine`.
    #[inline]
    pub fn n_input_cells(self) -> usize {
        match self {
            Self::Latency { n_features, .. } => n_features,
            Self::Population {
                n_features,
                cells_per_feature,
                ..
            } => n_features * cells_per_feature,
            Self::ShdPassthrough { geometry, .. } => geometry.n_inputs(),
        }
    }

    /// Number of ticks occupied by a single encoded frame.
    #[inline]
    pub fn frame_stride(self) -> Tick {
        match self {
            Self::Latency { max_delay, .. } => max_delay.saturating_add(1),
            Self::Population { .. } | Self::ShdPassthrough { .. } => 1,
        }
    }

    /// Measured round-trip quantization `info_loss()` of the fixed encoder.
    ///
    /// For `Latency` and `Population`, delegates directly to
    /// [`Encoder::info_loss`]. For `ShdPassthrough`, returns `0.0` at the spec
    /// level (per-trial clipped-event fraction is reported on [`EncodedTrial::info_loss`]).
    pub fn info_loss(self) -> f32 {
        match self {
            Self::Latency {
                n_features,
                max_delay,
                cell_offset,
            } => LatencyEncoder::new(n_features, max_delay, cell_offset).info_loss(),
            Self::Population {
                n_features,
                cells_per_feature,
                radius,
                cell_offset,
            } => PopulationEncoder::new(n_features, cells_per_feature, radius, cell_offset)
                .info_loss(),
            Self::ShdPassthrough { .. } => 0.0,
        }
    }

    /// Stable FNV-1a fingerprint for config hashing (GC3).
    pub fn fingerprint(self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        match self {
            Self::Latency {
                n_features,
                max_delay,
                cell_offset,
            } => {
                mix(&mut h, 1);
                mix(&mut h, n_features as u64);
                mix(&mut h, max_delay);
                mix(&mut h, cell_offset as u64);
            }
            Self::Population {
                n_features,
                cells_per_feature,
                radius,
                cell_offset,
            } => {
                mix(&mut h, 2);
                mix(&mut h, n_features as u64);
                mix(&mut h, cells_per_feature as u64);
                mix(&mut h, radius as u64);
                mix(&mut h, cell_offset as u64);
            }
            Self::ShdPassthrough { contract, geometry } => {
                mix(&mut h, 3);
                match contract {
                    ShdEventContract::PublishedDuration { frame_ms } => {
                        mix(&mut h, 1);
                        mix(&mut h, frame_ms as u64);
                    }
                    ShdEventContract::FixedWindow {
                        frames,
                        duration_ms,
                    } => {
                        mix(&mut h, 2);
                        mix(&mut h, frames as u64);
                        mix(&mut h, duration_ms.to_bits() as u64);
                    }
                }
                match geometry {
                    FrequencyGeometry::Channels700 => mix(&mut h, 1),
                    FrequencyGeometry::AdjacentSum5 => mix(&mut h, 2),
                }
            }
        }
        h
    }

    /// Encode a multi-frame `Sample` sequence into a deterministic [`EncodedTrial`].
    ///
    /// # Panics
    /// Panics if called on [`InputEncodingSpec::ShdPassthrough`] (use
    /// [`Self::encode_shd_events`] for `SHDEVT1` samples).
    pub fn encode_sequence(self, sequence: &[Sample], label: u32) -> EncodedTrial {
        let stride = self.frame_stride();
        let mut spikes = Vec::new();
        let info_loss = match self {
            Self::Latency {
                n_features,
                max_delay,
                cell_offset,
            } => {
                let enc = LatencyEncoder::new(n_features, max_delay, cell_offset);
                for (frame_i, sample) in sequence.iter().enumerate() {
                    let frame_offset = (frame_i as Tick).saturating_mul(stride);
                    for ev in enc.encode(sample) {
                        spikes.push(SpikeEvent {
                            t: frame_offset.saturating_add(ev.t),
                            cell: ev.cell,
                        });
                    }
                }
                enc.info_loss()
            }
            Self::Population {
                n_features,
                cells_per_feature,
                radius,
                cell_offset,
            } => {
                let enc =
                    PopulationEncoder::new(n_features, cells_per_feature, radius, cell_offset);
                for (frame_i, sample) in sequence.iter().enumerate() {
                    let frame_offset = (frame_i as Tick).saturating_mul(stride);
                    for ev in enc.encode(sample) {
                        spikes.push(SpikeEvent {
                            t: frame_offset.saturating_add(ev.t),
                            cell: ev.cell,
                        });
                    }
                }
                enc.info_loss()
            }
            Self::ShdPassthrough { .. } => {
                panic!("use encode_shd_events for ShdPassthrough encoding specs");
            }
        };
        spikes.sort_by(|a, b| a.t.cmp(&b.t).then(a.cell.cmp(&b.cell)));
        EncodedTrial {
            spec: self,
            label,
            n_frames: sequence.len(),
            spikes,
            info_loss,
        }
    }

    /// Encode a raw `SHDEVT1` [`ShdEventSample`] into a deterministic [`EncodedTrial`].
    ///
    /// Preserves every retained event as an individual [`SpikeEvent`] ordered by
    /// `(t, cell)` and records the clipped-event fraction in `info_loss`.
    ///
    /// # Panics
    /// Panics if called on a non-`ShdPassthrough` spec.
    pub fn encode_shd_events(self, sample: &ShdEventSample) -> EncodedTrial {
        let (contract, geometry) = match self {
            Self::ShdPassthrough { contract, geometry } => (contract, geometry),
            _ => panic!("encode_shd_events requires InputEncodingSpec::ShdPassthrough"),
        };

        let first_time_s = sample.events.first().map_or(0.0, |ev| ev.time_s);
        let last_time_s = sample.events.last().map_or(0.0, |ev| ev.time_s);
        let (n_frames, origin_s, duration_s) = match contract {
            ShdEventContract::PublishedDuration { frame_ms } => {
                let duration_s = frame_ms as f32 / 1_000.0;
                let shifted_last = (last_time_s - first_time_s).max(0.0);
                let n_steps = if sample.events.is_empty() {
                    1
                } else {
                    (shifted_last / duration_s).floor() as usize + 1
                };
                (n_steps.max(1), first_time_s, duration_s)
            }
            ShdEventContract::FixedWindow {
                frames,
                duration_ms,
            } => (frames, 0.0, duration_ms / 1_000.0 / frames as f32),
        };

        let mut spikes = Vec::with_capacity(sample.events.len());
        let mut clipped = 0usize;
        for ev in &sample.events {
            let Some(channel) = geometry.map_channel(ev.channel) else {
                clipped += 1;
                continue;
            };
            let shifted = ev.time_s - origin_s;
            if !shifted.is_finite() || shifted < 0.0 {
                clipped += 1;
                continue;
            }
            let frame = (shifted / duration_s).floor() as usize;
            if frame >= n_frames {
                clipped += 1;
                continue;
            }
            spikes.push(SpikeEvent {
                t: frame as Tick,
                cell: channel as CellId,
            });
        }
        spikes.sort_by(|a, b| a.t.cmp(&b.t).then(a.cell.cmp(&b.cell)));
        let info_loss = if sample.events.is_empty() {
            0.0
        } else {
            (clipped as f64 / sample.events.len() as f64) as f32
        };

        EncodedTrial {
            spec: self,
            label: sample.label,
            n_frames,
            spikes,
            info_loss,
        }
    }
}

/// One deterministically encoded trial shared by spiking and dense arms.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedTrial {
    pub spec: InputEncodingSpec,
    pub label: u32,
    pub n_frames: usize,
    pub spikes: Vec<SpikeEvent>,
    pub info_loss: f32,
}

impl EncodedTrial {
    /// Borrow the deterministically ordered spike event stream.
    #[inline]
    pub fn spikes(&self) -> &[SpikeEvent] {
        &self.spikes
    }

    /// Measured encoding information loss in `[0, 1]`.
    #[inline]
    pub fn info_loss(&self) -> f32 {
        self.info_loss
    }

    /// Deterministically reconstruct the multi-frame `Sample` sequence solely
    /// from [`Self::spikes`] and [`Self::spec`].
    ///
    /// Dense baselines consume this reconstructed representation so they receive
    /// the exact quantized information seen by spiking arms.
    pub fn reconstruct(&self) -> Vec<Sample> {
        let stride = self.spec.frame_stride();
        match self.spec {
            InputEncodingSpec::Latency {
                n_features,
                max_delay,
                cell_offset,
            } => {
                let enc = LatencyEncoder::new(n_features, max_delay, cell_offset);
                let mut per_frame: Vec<Vec<SpikeEvent>> = vec![Vec::new(); self.n_frames];
                for &ev in &self.spikes {
                    let frame_i = (ev.t / stride) as usize;
                    if frame_i < self.n_frames {
                        per_frame[frame_i].push(SpikeEvent {
                            t: ev.t - (frame_i as Tick) * stride,
                            cell: ev.cell,
                        });
                    }
                }
                per_frame
                    .iter()
                    .map(|frame_spikes| {
                        Sample::with_label(enc.reconstruct(frame_spikes), self.label)
                    })
                    .collect()
            }
            InputEncodingSpec::Population {
                n_features,
                cells_per_feature,
                radius,
                cell_offset,
            } => {
                let enc =
                    PopulationEncoder::new(n_features, cells_per_feature, radius, cell_offset);
                let mut per_frame: Vec<Vec<SpikeEvent>> = vec![Vec::new(); self.n_frames];
                for &ev in &self.spikes {
                    let frame_i = (ev.t / stride) as usize;
                    if frame_i < self.n_frames {
                        per_frame[frame_i].push(SpikeEvent {
                            t: ev.t - (frame_i as Tick) * stride,
                            cell: ev.cell,
                        });
                    }
                }
                per_frame
                    .iter()
                    .map(|frame_spikes| {
                        Sample::with_label(enc.reconstruct(frame_spikes), self.label)
                    })
                    .collect()
            }
            InputEncodingSpec::ShdPassthrough { geometry, .. } => {
                let n_in = geometry.n_inputs();
                let mut frames = vec![vec![0.0f32; n_in]; self.n_frames];
                for &ev in &self.spikes {
                    let frame_i = ev.t as usize;
                    let ch = ev.cell as usize;
                    if frame_i < self.n_frames && ch < n_in {
                        frames[frame_i][ch] += 1.0;
                    }
                }
                frames
                    .into_iter()
                    .map(|values| Sample::with_label(values, self.label))
                    .collect()
            }
        }
    }

    /// Reconstruct all frames and concatenate them into a single flat feature
    /// vector of length `n_frames * spec.n_features()`.
    pub fn reconstruct_flat(&self) -> Vec<f32> {
        let frames = self.reconstruct();
        let mut flat = Vec::with_capacity(self.n_frames * self.spec.n_features());
        for frame in frames {
            flat.extend_from_slice(&frame.values);
        }
        flat
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shd_contract::{frame_events, ShdEvent};
    use crate::CoincidenceTask;

    #[test]
    fn encoded_trial_latency_is_deterministic_across_repeated_seeded_runs() {
        let spec = InputEncodingSpec::latency(2, 8, 0);
        let mut task_a = CoincidenceTask::new(42, 8, 1);
        let mut task_b = CoincidenceTask::new(42, 8, 1);
        for _ in 0..16 {
            let (seq_a, label_a) = task_a.next_trial();
            let (seq_b, label_b) = task_b.next_trial();
            let enc_a = spec.encode_sequence(&seq_a, label_a);
            let enc_b = spec.encode_sequence(&seq_b, label_b);
            assert_eq!(enc_a.spikes(), enc_b.spikes());
            assert_eq!(enc_a.info_loss().to_bits(), enc_b.info_loss().to_bits());
            assert_eq!(enc_a.info_loss(), spec.info_loss());
            assert!(enc_a.info_loss() > 0.0 && enc_a.info_loss().is_finite());
            assert_eq!(enc_a.reconstruct(), enc_b.reconstruct());
            assert_eq!(enc_a.reconstruct().len(), 8);
            assert_eq!(enc_a.reconstruct_flat().len(), 16);
        }
    }

    #[test]
    fn encoded_trial_population_is_deterministic_across_repeated_seeded_runs() {
        let spec = InputEncodingSpec::population(2, 6, 1, 0);
        let mut task_a = CoincidenceTask::new(99, 8, 1);
        let mut task_b = CoincidenceTask::new(99, 8, 1);
        for _ in 0..16 {
            let (seq_a, label_a) = task_a.next_trial();
            let (seq_b, label_b) = task_b.next_trial();
            let enc_a = spec.encode_sequence(&seq_a, label_a);
            let enc_b = spec.encode_sequence(&seq_b, label_b);
            assert_eq!(enc_a.spikes(), enc_b.spikes());
            assert_eq!(enc_a.info_loss().to_bits(), enc_b.info_loss().to_bits());
            assert_eq!(enc_a.info_loss(), spec.info_loss());
            assert!(enc_a.info_loss().is_finite() && enc_a.info_loss() >= 0.0);
            assert_eq!(enc_a.reconstruct(), enc_b.reconstruct());
            assert_eq!(enc_a.reconstruct().len(), 8);
            assert_eq!(spec.n_input_cells(), 12);
        }
    }

    #[test]
    fn shd_passthrough_matches_frame_events_counts_and_reports_clip_loss() {
        let sample = ShdEventSample {
            label: 7,
            events: vec![
                ShdEvent {
                    time_s: 0.100,
                    channel: 0,
                },
                ShdEvent {
                    time_s: 0.100,
                    channel: 0,
                },
                ShdEvent {
                    time_s: 0.111,
                    channel: 4,
                },
                ShdEvent {
                    time_s: 1.450,
                    channel: 699,
                },
            ],
        };
        let contract = ShdEventContract::fixed(100).unwrap();
        let geometry = FrequencyGeometry::AdjacentSum5;
        let spec = InputEncodingSpec::shd_passthrough(contract, geometry);
        let trial = spec.encode_shd_events(&sample);
        let framed = frame_events(&sample, contract, geometry);

        assert_eq!(trial.spikes().len(), framed.retained_events);
        assert!((trial.info_loss() - 0.25).abs() < 1e-6);
        let recon = trial.reconstruct();
        assert_eq!(recon.len(), framed.valid_steps());
        for (t, sparse) in framed.frames.iter().enumerate() {
            for &(ch, count) in &sparse.values {
                assert_eq!(recon[t].values[ch], count);
            }
        }
    }

    #[test]
    fn spec_fingerprints_separate_encoder_variants() {
        let a = InputEncodingSpec::latency(2, 8, 0);
        let b = InputEncodingSpec::latency(2, 4, 0);
        let c = InputEncodingSpec::population(2, 4, 1, 0);
        let d = InputEncodingSpec::shd_passthrough(
            ShdEventContract::fixed(100).unwrap(),
            FrequencyGeometry::Channels700,
        );
        assert_ne!(a.fingerprint(), b.fingerprint());
        assert_ne!(a.fingerprint(), c.fingerprint());
        assert_ne!(a.fingerprint(), d.fingerprint());
        assert_ne!(c.fingerprint(), d.fingerprint());
    }
}
