//! Unified count-preserving event-cache format (`BINNEVT1`), spatial-temporal
//! framing, subject sidecars (`DVSSBJ1`), and `binning.json` provenance
//! manifests across audio (SHD) and vision (N-MNIST, DVS128 Gesture) streams.
//!
//! Backward compatibility: [`read_any_event_cache`] reads both `BINNEVT1` and
//! legacy `SHDEVT1` caches without altering existing `SHDEVT1` files or hashes.
//!
//! GC4 compliance: this module exposes only fixed passthrough readers, writers,
//! and framers — no `train` or `fit` methods.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::shd_contract::{
    read_event_cache, FramedShdSample, FrequencyGeometry, ShdEvent, ShdEventContract,
    ShdEventSample, SparseFrame, SHD_EVENT_MAGIC,
};

/// Magic bytes for the unified count-preserving event cache format.
pub const BINN_EVENT_MAGIC: &[u8; 8] = b"BINNEVT1";
/// Magic bytes for the DVS128 Gesture positional subject sidecar (`DVSSBJ1`).
pub const DVS_SUBJECT_MAGIC: &[u8; 8] = b"DVSSBJ1\0";
/// Current schema tag for `binning.json` provenance manifests beside `BINNEVT1` caches.
pub const BINNING_MANIFEST_SCHEMA: &str = "binnevt1-binning-v1";

/// Event stream modality stored in a `BINNEVT1` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EventModality {
    /// 1D audio / cochlear channel stream: `(time_s: f32, channel: u16)`.
    Audio1D = 1,
    /// 2D event-camera stream: `(time_us: u32, x: u16, y: u16, polarity: u8)`.
    Vision2D = 2,
}

impl EventModality {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Audio1D => "audio-1d",
            Self::Vision2D => "vision-2d",
        }
    }

    pub fn from_u8(raw: u8) -> Result<Self, String> {
        match raw {
            1 => Ok(Self::Audio1D),
            2 => Ok(Self::Vision2D),
            other => Err(format!("unknown BINNEVT1 modality byte: {other}")),
        }
    }

    pub fn from_str_id(raw: &str) -> Result<Self, String> {
        match raw {
            "audio-1d" => Ok(Self::Audio1D),
            "vision-2d" => Ok(Self::Vision2D),
            other => Err(format!("unknown modality string: {other}")),
        }
    }
}

/// Explicit sensor and dataset metadata stored at the start of every `BINNEVT1` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventStreamHeader {
    pub modality: EventModality,
    /// Sensor width (for audio, equals channel count e.g. 700).
    pub width: u16,
    /// Sensor height (for audio, 1).
    pub height: u16,
    /// Number of polarities (1 for audio, 2 for ON/OFF DVS/ATIS).
    pub polarities: u8,
    /// Number of classification labels.
    pub n_classes: u16,
    /// Number of samples in this split file.
    pub n_samples: u32,
}

/// Packed audio event record (`time_s`, `channel`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioEvent {
    pub time_s: f32,
    pub channel: u16,
}

/// Packed vision event record (`time_us`, `x`, `y`, `polarity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionEvent {
    pub time_us: u32,
    pub x: u16,
    pub y: u16,
    pub polarity: u8,
}

/// Unified event record across audio and vision modalities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EventRecord {
    Audio(AudioEvent),
    Vision(VisionEvent),
}

impl EventRecord {
    /// Event timestamp in seconds.
    pub fn time_s(self) -> f32 {
        match self {
            Self::Audio(e) => e.time_s,
            Self::Vision(e) => e.time_us as f32 * 1e-6,
        }
    }
}

/// One labeled event-stream sample.
#[derive(Clone, Debug, PartialEq)]
pub struct EventSample {
    pub label: u32,
    pub events: Vec<EventRecord>,
}

impl EventSample {
    /// Maximum finite event timestamp in seconds across this sample.
    pub fn max_time_s(&self) -> f64 {
        self.events
            .iter()
            .map(|e| f64::from(e.time_s()))
            .filter(|t| t.is_finite() && *t >= 0.0)
            .fold(0.0_f64, f64::max)
    }

    /// Convert a legacy [`ShdEventSample`] into a unified [`EventSample`].
    pub fn from_shd(sample: &ShdEventSample) -> Self {
        Self {
            label: sample.label,
            events: sample
                .events
                .iter()
                .map(|e| {
                    EventRecord::Audio(AudioEvent {
                        time_s: e.time_s,
                        channel: e.channel,
                    })
                })
                .collect(),
        }
    }

    /// Convert an audio [`EventSample`] back to [`ShdEventSample`] when all events are audio.
    pub fn to_shd(&self) -> Result<ShdEventSample, String> {
        let mut events = Vec::with_capacity(self.events.len());
        for ev in &self.events {
            match *ev {
                EventRecord::Audio(a) => events.push(ShdEvent {
                    time_s: a.time_s,
                    channel: a.channel,
                }),
                EventRecord::Vision(_) => {
                    return Err("cannot convert Vision2D sample to ShdEventSample".into());
                }
            }
        }
        Ok(ShdEventSample {
            label: self.label,
            events,
        })
    }
}

/// Loaded train/test event-stream split with explicit metadata and optional manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct EventSplit {
    pub dataset: String,
    pub header: EventStreamHeader,
    pub train: Vec<EventSample>,
    pub test: Vec<EventSample>,
    /// Optional positional subject/speaker IDs for train split.
    pub train_subjects: Option<Vec<u16>>,
    /// Optional positional subject/speaker IDs for test split.
    pub test_subjects: Option<Vec<u16>>,
    /// Provenance manifest when present on disk.
    pub manifest: Option<BinningManifest>,
    /// True when loaded from a CI fixture directory or synthesized in memory.
    pub fixture: bool,
}

/// Spatial pooling geometry for 2D event-camera streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpatialGeometry {
    /// N-MNIST native 34x34x2 = 2,312 channels (1x1 pooling).
    NmnistFull,
    /// N-MNIST 2x2 pooled to 17x17x2 = 578 channels.
    NmnistPooled17,
    /// DVS128 Gesture 4x4 pooled from 128x128x2 to 32x32x2 = 2,048 channels.
    DvsGesturePooled32,
    /// DVS128 Gesture 8x8 pooled from 128x128x2 to 16x16x2 = 512 channels.
    DvsGesturePooled16,
    /// Custom sensor dimensions and integer spatial pooling factors.
    Custom {
        width: u16,
        height: u16,
        polarities: u8,
        pool_x: u16,
        pool_y: u16,
    },
}

impl SpatialGeometry {
    pub const fn sensor_width(self) -> usize {
        match self {
            Self::NmnistFull | Self::NmnistPooled17 => 34,
            Self::DvsGesturePooled32 | Self::DvsGesturePooled16 => 128,
            Self::Custom { width, .. } => width as usize,
        }
    }

    pub const fn sensor_height(self) -> usize {
        match self {
            Self::NmnistFull | Self::NmnistPooled17 => 34,
            Self::DvsGesturePooled32 | Self::DvsGesturePooled16 => 128,
            Self::Custom { height, .. } => height as usize,
        }
    }

    pub const fn polarities(self) -> usize {
        match self {
            Self::NmnistFull
            | Self::NmnistPooled17
            | Self::DvsGesturePooled32
            | Self::DvsGesturePooled16 => 2,
            Self::Custom { polarities, .. } => polarities as usize,
        }
    }

    pub const fn pool_x(self) -> usize {
        match self {
            Self::NmnistFull => 1,
            Self::NmnistPooled17 => 2,
            Self::DvsGesturePooled32 => 4,
            Self::DvsGesturePooled16 => 8,
            Self::Custom { pool_x, .. } => {
                if pool_x == 0 {
                    1
                } else {
                    pool_x as usize
                }
            }
        }
    }

    pub const fn pool_y(self) -> usize {
        match self {
            Self::NmnistFull => 1,
            Self::NmnistPooled17 => 2,
            Self::DvsGesturePooled32 => 4,
            Self::DvsGesturePooled16 => 8,
            Self::Custom { pool_y, .. } => {
                if pool_y == 0 {
                    1
                } else {
                    pool_y as usize
                }
            }
        }
    }

    pub const fn out_width(self) -> usize {
        self.sensor_width() / self.pool_x()
    }

    pub const fn out_height(self) -> usize {
        self.sensor_height() / self.pool_y()
    }

    pub const fn n_inputs(self) -> usize {
        self.out_width() * self.out_height() * self.polarities()
    }

    /// Map `(x, y, polarity)` to a flat channel index `p * (out_h * out_w) + py * out_w + px`.
    pub const fn map_pixel(self, x: u16, y: u16, polarity: u8) -> Option<usize> {
        let x = x as usize;
        let y = y as usize;
        let p = polarity as usize;
        if x >= self.sensor_width() || y >= self.sensor_height() || p >= self.polarities() {
            return None;
        }
        let px = x / self.pool_x();
        let py = y / self.pool_y();
        let ow = self.out_width();
        let oh = self.out_height();
        if px >= ow || py >= oh {
            return None;
        }
        Some((p * oh + py) * ow + px)
    }

    pub fn id(self) -> String {
        match self {
            Self::NmnistFull => "nmnist-34x34x2".into(),
            Self::NmnistPooled17 => "nmnist-17x17x2".into(),
            Self::DvsGesturePooled32 => "dvs-gesture-32x32x2".into(),
            Self::DvsGesturePooled16 => "dvs-gesture-16x16x2".into(),
            Self::Custom {
                width,
                height,
                polarities,
                pool_x,
                pool_y,
            } => format!(
                "custom-{}x{}x{}-pool{}x{}",
                width, height, polarities, pool_x, pool_y
            ),
        }
    }
}

/// Unified channel/spatial geometry for audio or vision event streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FramingGeometry {
    Frequency(FrequencyGeometry),
    Spatial(SpatialGeometry),
}

impl FramingGeometry {
    pub const fn n_inputs(self) -> usize {
        match self {
            Self::Frequency(f) => f.n_inputs(),
            Self::Spatial(s) => s.n_inputs(),
        }
    }

    pub fn id(self) -> String {
        match self {
            Self::Frequency(f) => f.id().to_string(),
            Self::Spatial(s) => s.id(),
        }
    }

    pub fn map_event(self, event: EventRecord) -> Option<usize> {
        match (self, event) {
            (Self::Frequency(f), EventRecord::Audio(a)) => f.map_channel(a.channel),
            (Self::Spatial(s), EventRecord::Vision(v)) => s.map_pixel(v.x, v.y, v.polarity),
            _ => None,
        }
    }
}

/// Temporal binning contract for framing count-preserving event streams.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TemporalFraming {
    /// Fixed number of frames spanning `[0, duration_ms)`.
    FixedWindow { frames: usize, duration_ms: f32 },
    /// Variable number of frames of fixed width `frame_ms`, anchored at the first event.
    FixedDt { frame_ms: u32 },
}

impl TemporalFraming {
    pub fn from_shd_contract(contract: ShdEventContract) -> Self {
        match contract {
            ShdEventContract::PublishedDuration { frame_ms } => Self::FixedDt { frame_ms },
            ShdEventContract::FixedWindow {
                frames,
                duration_ms,
            } => Self::FixedWindow {
                frames,
                duration_ms,
            },
        }
    }

    pub fn dt_ms(self) -> f32 {
        match self {
            Self::FixedWindow {
                frames,
                duration_ms,
            } => duration_ms / frames.max(1) as f32,
            Self::FixedDt { frame_ms } => frame_ms as f32,
        }
    }

    pub fn id(self) -> String {
        match self {
            Self::FixedWindow {
                frames,
                duration_ms,
            } => format!("fixed-t{frames}-{duration_ms:.0}ms"),
            Self::FixedDt { frame_ms } => format!("fixed-dt-{frame_ms}ms"),
        }
    }
}

/// Count-preserving sparse-framed sample produced by [`frame_event_sample`].
#[derive(Clone, Debug, PartialEq)]
pub struct FramedEventSample {
    pub label: u32,
    pub frames: Vec<SparseFrame>,
    pub n_inputs: usize,
    pub dt_ms: f32,
    pub original_events: usize,
    pub retained_events: usize,
    pub clipped_events: usize,
    pub first_time_s: f32,
    pub last_time_s: f32,
}

impl FramedEventSample {
    pub fn valid_steps(&self) -> usize {
        self.frames.len()
    }

    pub fn retained_fraction(&self) -> f64 {
        if self.original_events == 0 {
            1.0
        } else {
            self.retained_events as f64 / self.original_events as f64
        }
    }

    /// Stable FNV-1a digest over dimensions, label, and exact sparse f32 values.
    ///
    /// Matches [`FramedShdSample::fingerprint`] byte-for-byte on identical frames.
    pub fn fingerprint(&self) -> u64 {
        fn mix(hash: &mut u64, bytes: &[u8]) {
            for byte in bytes {
                *hash ^= *byte as u64;
                *hash = hash.wrapping_mul(0x100_0000_01b3);
            }
        }
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        mix(&mut hash, &self.label.to_le_bytes());
        mix(&mut hash, &(self.frames.len() as u64).to_le_bytes());
        mix(&mut hash, &(self.n_inputs as u64).to_le_bytes());
        mix(&mut hash, &self.dt_ms.to_bits().to_le_bytes());
        for (t, frame) in self.frames.iter().enumerate() {
            mix(&mut hash, &(t as u64).to_le_bytes());
            for &(channel, value) in &frame.values {
                mix(&mut hash, &(channel as u64).to_le_bytes());
                mix(&mut hash, &value.to_bits().to_le_bytes());
            }
        }
        hash
    }

    /// Convert to [`FramedShdSample`] so existing SHD bridges consume it directly.
    pub fn to_framed_shd_sample(&self) -> FramedShdSample {
        FramedShdSample {
            label: self.label,
            frames: self.frames.clone(),
            n_inputs: self.n_inputs,
            dt_ms: self.dt_ms,
            original_events: self.original_events,
            retained_events: self.retained_events,
            clipped_events: self.clipped_events,
            first_time_s: self.first_time_s,
            last_time_s: self.last_time_s,
        }
    }
}

/// Deterministic, count-preserving runtime framing of an [`EventSample`].
pub fn frame_event_sample(
    sample: &EventSample,
    framing: TemporalFraming,
    geometry: FramingGeometry,
) -> FramedEventSample {
    let first_time_s = sample.events.first().map_or(0.0, |e| e.time_s());
    let last_time_s = sample.events.last().map_or(0.0, |e| e.time_s());
    let (n_steps, origin_s, duration_s) = match framing {
        TemporalFraming::FixedDt { frame_ms } => {
            let duration_s = frame_ms.max(1) as f32 / 1_000.0;
            let shifted_last = (last_time_s - first_time_s).max(0.0);
            let n_steps = if sample.events.is_empty() {
                1
            } else {
                (shifted_last / duration_s).floor() as usize + 1
            };
            (n_steps.max(1), first_time_s, duration_s)
        }
        TemporalFraming::FixedWindow {
            frames,
            duration_ms,
        } => {
            let steps = frames.max(1);
            (steps, 0.0, duration_ms.max(1e-3) / 1_000.0 / steps as f32)
        }
    };

    let mut sparse: Vec<BTreeMap<usize, f32>> = (0..n_steps).map(|_| BTreeMap::new()).collect();
    let mut retained_events = 0usize;
    let mut clipped_events = 0usize;

    for &event in &sample.events {
        let Some(channel) = geometry.map_event(event) else {
            clipped_events += 1;
            continue;
        };
        let shifted = event.time_s() - origin_s;
        if !shifted.is_finite() || shifted < 0.0 {
            clipped_events += 1;
            continue;
        }
        let frame = (shifted / duration_s).floor() as usize;
        if frame >= n_steps {
            clipped_events += 1;
            continue;
        }
        *sparse[frame].entry(channel).or_insert(0.0) += 1.0;
        retained_events += 1;
    }

    let frames = sparse
        .into_iter()
        .map(|values| SparseFrame {
            values: values.into_iter().collect(),
        })
        .collect();

    FramedEventSample {
        label: sample.label,
        frames,
        n_inputs: geometry.n_inputs(),
        dt_ms: framing.dt_ms(),
        original_events: sample.events.len(),
        retained_events,
        clipped_events,
        first_time_s,
        last_time_s,
    }
}

/// Compute the shared maximum event time (seconds) across a slice of samples.
pub fn split_horizon_s(samples: &[EventSample]) -> f64 {
    samples
        .iter()
        .map(EventSample::max_time_s)
        .fold(0.0_f64, f64::max)
}

// ---------------------------------------------------------------------------
// BINNEVT1 binary reader & writer
// ---------------------------------------------------------------------------

/// Write a `BINNEVT1` event-cache file.
///
/// Binary layout (little-endian throughout):
/// - `magic`: `[u8; 8]` = `b"BINNEVT1"`
/// - `modality`: `u8` (1 = Audio1D, 2 = Vision2D)
/// - `polarities`: `u8`
/// - `width`: `u16`
/// - `height`: `u16`
/// - `n_classes`: `u16`
/// - `n_samples`: `u32`
/// - repeated `n_samples` times:
///   - `label`: `u32`
///   - `n_events`: `u32`
///   - if Audio1D: `n_events` × `(time_s: f32, channel: u16, reserved: u16)` (8 bytes)
///   - if Vision2D: `n_events` × `(time_us: u32, x: u16, y: u16, polarity: u8, reserved: u8)` (10 bytes)
pub fn write_binnevt1(
    path: &Path,
    header: EventStreamHeader,
    samples: &[EventSample],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let file =
        File::create(path).map_err(|e| format!("create BINNEVT1 {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(BINN_EVENT_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&[header.modality as u8, header.polarities])
        .map_err(|e| e.to_string())?;
    write_u16(&mut w, header.width)?;
    write_u16(&mut w, header.height)?;
    write_u16(&mut w, header.n_classes)?;
    write_u32(&mut w, samples.len() as u32)?;

    for (idx, sample) in samples.iter().enumerate() {
        write_u32(&mut w, sample.label)?;
        write_u32(&mut w, sample.events.len() as u32)?;
        for &ev in &sample.events {
            match (header.modality, ev) {
                (EventModality::Audio1D, EventRecord::Audio(a)) => {
                    write_f32(&mut w, a.time_s)?;
                    write_u16(&mut w, a.channel)?;
                    write_u16(&mut w, 0)?;
                }
                (EventModality::Vision2D, EventRecord::Vision(v)) => {
                    write_u32(&mut w, v.time_us)?;
                    write_u16(&mut w, v.x)?;
                    write_u16(&mut w, v.y)?;
                    w.write_all(&[v.polarity, 0]).map_err(|e| e.to_string())?;
                }
                _ => {
                    return Err(format!(
                        "event modality mismatch at sample {idx} in {}",
                        path.display()
                    ));
                }
            }
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Read only the header of a `BINNEVT1` file.
pub fn read_binnevt1_header(path: &Path) -> Result<EventStreamHeader, String> {
    let mut reader = BufReader::new(
        File::open(path).map_err(|e| format!("open BINNEVT1 {}: {e}", path.display()))?,
    );
    read_binnevt1_header_from(&mut reader, path)
}

/// Read the sample count declared by either a `BINNEVT1` or legacy `SHDEVT1` cache.
pub fn read_binnevt1_count(path: &Path) -> Result<usize, String> {
    let mut reader = BufReader::new(
        File::open(path).map_err(|e| format!("open event cache {}: {e}", path.display()))?,
    );
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|e| format!("read magic {}: {e}", path.display()))?;
    if &magic == BINN_EVENT_MAGIC {
        let mut meta = [0u8; 2];
        reader.read_exact(&mut meta).map_err(|e| e.to_string())?;
        let _w = read_u16(&mut reader)?;
        let _h = read_u16(&mut reader)?;
        let _c = read_u16(&mut reader)?;
        Ok(read_u32(&mut reader)? as usize)
    } else if &magic == SHD_EVENT_MAGIC {
        Ok(read_u32(&mut reader)? as usize)
    } else {
        Err(format!("unknown event cache magic in {}", path.display()))
    }
}

/// Read a `BINNEVT1` event cache with optional prefix limit `max_samples`.
///
/// Mirrors [`read_event_cache`]: requesting more samples than the file holds is
/// an error rather than a silent short read.
pub fn read_binnevt1(
    path: &Path,
    max_samples: Option<usize>,
) -> Result<(EventStreamHeader, Vec<EventSample>), String> {
    let mut reader = BufReader::new(
        File::open(path).map_err(|e| format!("open BINNEVT1 {}: {e}", path.display()))?,
    );
    let header = read_binnevt1_header_from(&mut reader, path)?;
    let n_file = header.n_samples as usize;
    if let Some(requested) = max_samples {
        if requested > n_file {
            return Err(format!(
                "BINNEVT1 cache {} holds {n_file} samples and {requested} were requested",
                path.display()
            ));
        }
    }
    let n = max_samples.unwrap_or(n_file);
    let record_bytes = match header.modality {
        EventModality::Audio1D => 8usize,
        EventModality::Vision2D => 10usize,
    };
    let mut samples = Vec::with_capacity(n);
    for index in 0..n_file {
        let label = read_u32(&mut reader)?;
        let n_events = read_u32(&mut reader)? as usize;
        if index < n {
            let mut events = Vec::with_capacity(n_events);
            match header.modality {
                EventModality::Audio1D => {
                    for _ in 0..n_events {
                        let time_s = read_f32(&mut reader)?;
                        let channel = read_u16(&mut reader)?;
                        let _reserved = read_u16(&mut reader)?;
                        events.push(EventRecord::Audio(AudioEvent { time_s, channel }));
                    }
                }
                EventModality::Vision2D => {
                    for _ in 0..n_events {
                        let time_us = read_u32(&mut reader)?;
                        let x = read_u16(&mut reader)?;
                        let y = read_u16(&mut reader)?;
                        let mut tail = [0u8; 2];
                        reader.read_exact(&mut tail).map_err(|e| e.to_string())?;
                        events.push(EventRecord::Vision(VisionEvent {
                            time_us,
                            x,
                            y,
                            polarity: tail[0],
                        }));
                    }
                }
            }
            samples.push(EventSample { label, events });
        } else {
            let bytes = n_events
                .checked_mul(record_bytes)
                .ok_or_else(|| "BINNEVT1 skip overflow".to_string())?;
            std::io::copy(
                &mut reader.by_ref().take(bytes as u64),
                &mut std::io::sink(),
            )
            .map_err(|e| e.to_string())?;
        }
    }
    Ok((header, samples))
}

/// Read either a `BINNEVT1` cache or a legacy `SHDEVT1` cache seamlessly.
pub fn read_any_event_cache(
    path: &Path,
    max_samples: Option<usize>,
) -> Result<(EventStreamHeader, Vec<EventSample>), String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic)
        .map_err(|e| format!("read magic {}: {e}", path.display()))?;
    drop(file);

    if &magic == BINN_EVENT_MAGIC {
        read_binnevt1(path, max_samples)
    } else if &magic == SHD_EVENT_MAGIC {
        let legacy = read_event_cache(path, max_samples)?;
        let n_file = crate::shd_contract::read_event_cache_count(path)? as u32;
        let header = EventStreamHeader {
            modality: EventModality::Audio1D,
            width: 700,
            height: 1,
            polarities: 1,
            n_classes: 20,
            n_samples: n_file,
        };
        let samples = legacy.iter().map(EventSample::from_shd).collect();
        Ok((header, samples))
    } else {
        Err(format!(
            "unsupported event cache magic in {} (expected BINNEVT1 or SHDEVT1)",
            path.display()
        ))
    }
}

fn read_binnevt1_header_from(
    reader: &mut impl Read,
    path: &Path,
) -> Result<EventStreamHeader, String> {
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|e| format!("read magic {}: {e}", path.display()))?;
    if &magic != BINN_EVENT_MAGIC {
        return Err(format!("bad BINNEVT1 magic in {}", path.display()));
    }
    let mut meta = [0u8; 2];
    reader.read_exact(&mut meta).map_err(|e| e.to_string())?;
    let modality = EventModality::from_u8(meta[0])?;
    let polarities = meta[1];
    let width = read_u16(reader)?;
    let height = read_u16(reader)?;
    let n_classes = read_u16(reader)?;
    let n_samples = read_u32(reader)?;
    Ok(EventStreamHeader {
        modality,
        width,
        height,
        polarities,
        n_classes,
        n_samples,
    })
}

// ---------------------------------------------------------------------------
// Positional subject sidecar (`DVSSBJ1`, analogous to `SHDSPK1`)
// ---------------------------------------------------------------------------

/// Write a positional `DVSSBJ1` subject sidecar (`magic[8] + u32 count + count × u16`).
pub fn write_subject_sidecar(path: &Path, subjects: &[u16]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let mut w = BufWriter::new(
        File::create(path)
            .map_err(|e| format!("create subject sidecar {}: {e}", path.display()))?,
    );
    w.write_all(DVS_SUBJECT_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut w, subjects.len() as u32)?;
    for &subj in subjects {
        write_u16(&mut w, subj)?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Read a positional `DVSSBJ1` subject sidecar and reject trailing bytes.
pub fn read_subject_sidecar(path: &Path) -> Result<Vec<u16>, String> {
    let mut reader = BufReader::new(
        File::open(path).map_err(|e| format!("open subject sidecar {}: {e}", path.display()))?,
    );
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|e| format!("read magic {}: {e}", path.display()))?;
    if &magic != DVS_SUBJECT_MAGIC {
        return Err(format!("bad DVSSBJ1 magic in {}", path.display()));
    }
    let count = read_u32(&mut reader)? as usize;
    let mut subjects = Vec::with_capacity(count);
    for _ in 0..count {
        subjects.push(read_u16(&mut reader)?);
    }
    let mut trailing = [0u8; 1];
    if reader.read(&mut trailing).map_err(|e| e.to_string())? != 0 {
        return Err(format!(
            "DVSSBJ1 subject sidecar {} declares {count} subjects and has trailing bytes",
            path.display()
        ));
    }
    Ok(subjects)
}

// ---------------------------------------------------------------------------
// `binning.json` provenance manifest (stdlib-only JSON; no serde)
// ---------------------------------------------------------------------------

/// Provenance manifest stored as `binning.json` beside `BINNEVT1` caches.
#[derive(Clone, Debug, PartialEq)]
pub struct BinningManifest {
    pub schema: String,
    pub dataset: String,
    pub modality: EventModality,
    pub sensor_width: u16,
    pub sensor_height: u16,
    pub polarities: u8,
    pub n_classes: u16,
    pub train_horizon_s: f64,
    pub test_horizon_s: f64,
    pub shared_horizon_s: f64,
    pub pool_x: u16,
    pub pool_y: u16,
    pub n_train: usize,
    pub n_test: usize,
    pub train_sha256: String,
    pub test_sha256: String,
}

impl BinningManifest {
    pub fn to_json(&self) -> String {
        format!(
            "{{\n\
               \"schema\": \"{}\",\n\
               \"dataset\": \"{}\",\n\
               \"modality\": \"{}\",\n\
               \"sensor_width\": {},\n\
               \"sensor_height\": {},\n\
               \"polarities\": {},\n\
               \"n_classes\": {},\n\
               \"train_horizon_s\": {:.9},\n\
               \"test_horizon_s\": {:.9},\n\
               \"shared_horizon_s\": {:.9},\n\
               \"pool_x\": {},\n\
               \"pool_y\": {},\n\
               \"n_train\": {},\n\
               \"n_test\": {},\n\
               \"train_sha256\": \"{}\",\n\
               \"test_sha256\": \"{}\"\n\
             }}\n",
            self.schema,
            self.dataset,
            self.modality.as_str(),
            self.sensor_width,
            self.sensor_height,
            self.polarities,
            self.n_classes,
            self.train_horizon_s,
            self.test_horizon_s,
            self.shared_horizon_s,
            self.pool_x,
            self.pool_y,
            self.n_train,
            self.n_test,
            self.train_sha256,
            self.test_sha256,
        )
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let schema = json_str(text, "schema")?;
        if schema != BINNING_MANIFEST_SCHEMA {
            return Err(format!(
                "unsupported binning.json schema `{schema}` (expected `{BINNING_MANIFEST_SCHEMA}`)"
            ));
        }
        let dataset = json_str(text, "dataset")?;
        let modality = EventModality::from_str_id(&json_str(text, "modality")?)?;
        let sensor_width = json_u64(text, "sensor_width")? as u16;
        let sensor_height = json_u64(text, "sensor_height")? as u16;
        let polarities = json_u64(text, "polarities")? as u8;
        let n_classes = json_u64(text, "n_classes")? as u16;
        let train_horizon_s = json_f64(text, "train_horizon_s")?;
        let test_horizon_s = json_f64(text, "test_horizon_s")?;
        let shared_horizon_s = json_f64(text, "shared_horizon_s")?;
        let pool_x = json_u64(text, "pool_x")? as u16;
        let pool_y = json_u64(text, "pool_y")? as u16;
        let n_train = json_u64(text, "n_train")? as usize;
        let n_test = json_u64(text, "n_test")? as usize;
        let train_sha256 = json_str(text, "train_sha256")?;
        let test_sha256 = json_str(text, "test_sha256")?;
        Ok(Self {
            schema,
            dataset,
            modality,
            sensor_width,
            sensor_height,
            polarities,
            n_classes,
            train_horizon_s,
            test_horizon_s,
            shared_horizon_s,
            pool_x,
            pool_y,
            n_train,
            n_test,
            train_sha256,
            test_sha256,
        })
    }
}

/// Write `binning.json` inside `dir`.
pub fn write_binning_manifest(dir: &Path, manifest: &BinningManifest) -> Result<(), String> {
    let path = dir.join("binning.json");
    fs::write(&path, manifest.to_json()).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Read `binning.json` inside `dir`.
pub fn read_binning_manifest(dir: &Path) -> Result<BinningManifest, String> {
    let path = dir.join("binning.json");
    let text = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    BinningManifest::from_json(&text)
}

/// Verify `binning.json` against `train.events` and `test.events` in `dir`.
///
/// Checks schema version, shared horizon consistency (`shared_horizon_s >= max(train, test)`),
/// sample counts, sensor headers, and SHA-256 digests of both split files.
pub fn verify_binning_manifest(dir: &Path) -> Result<BinningManifest, String> {
    let manifest = read_binning_manifest(dir)?;
    let train_path = dir.join("train.events");
    let test_path = dir.join("test.events");
    if !train_path.is_file() || !test_path.is_file() {
        return Err(format!(
            "missing train.events or test.events under {}",
            dir.display()
        ));
    }
    let train_hdr = read_binnevt1_header(&train_path)?;
    let test_hdr = read_binnevt1_header(&test_path)?;
    if train_hdr.n_samples as usize != manifest.n_train {
        return Err(format!(
            "binning.json n_train={} disagrees with train.events header n_samples={}",
            manifest.n_train, train_hdr.n_samples
        ));
    }
    if test_hdr.n_samples as usize != manifest.n_test {
        return Err(format!(
            "binning.json n_test={} disagrees with test.events header n_samples={}",
            manifest.n_test, test_hdr.n_samples
        ));
    }
    if train_hdr.modality != manifest.modality
        || test_hdr.modality != manifest.modality
        || train_hdr.width != manifest.sensor_width
        || train_hdr.height != manifest.sensor_height
        || train_hdr.polarities != manifest.polarities
        || train_hdr.n_classes != manifest.n_classes
    {
        return Err(format!(
            "binning.json sensor metadata disagrees with BINNEVT1 headers in {}",
            dir.display()
        ));
    }
    let expected_shared = manifest.train_horizon_s.max(manifest.test_horizon_s);
    if !manifest.shared_horizon_s.is_finite() || manifest.shared_horizon_s + 1e-9 < expected_shared
    {
        return Err(format!(
            "binning.json shared_horizon_s={} is smaller than max(train={}, test={})",
            manifest.shared_horizon_s, manifest.train_horizon_s, manifest.test_horizon_s
        ));
    }
    let actual_train_sha = sha256_file_hex(&train_path)?;
    if actual_train_sha != manifest.train_sha256 {
        return Err(format!(
            "train.events SHA-256 mismatch: manifest={} actual={}",
            manifest.train_sha256, actual_train_sha
        ));
    }
    let actual_test_sha = sha256_file_hex(&test_path)?;
    if actual_test_sha != manifest.test_sha256 {
        return Err(format!(
            "test.events SHA-256 mismatch: manifest={} actual={}",
            manifest.test_sha256, actual_test_sha
        ));
    }
    Ok(manifest)
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies)
// ---------------------------------------------------------------------------

/// Compute lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Compute lowercase hex SHA-256 digest of a file on disk.
pub fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {} for sha256: {e}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    #[allow(clippy::chunks_exact_to_as_chunks)]
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Minimal stdlib JSON field extraction helpers
// ---------------------------------------------------------------------------

fn find_json_value<'a>(text: &'a str, key: &str) -> Result<&'a str, String> {
    let needle = format!("\"{key}\"");
    let pos = text
        .find(&needle)
        .ok_or_else(|| format!("missing key `{key}` in binning.json"))?;
    let after_key = &text[pos + needle.len()..];
    let colon = after_key
        .find(':')
        .ok_or_else(|| format!("missing `:` after key `{key}` in binning.json"))?;
    Ok(after_key[colon + 1..].trim_start())
}

fn json_str(text: &str, key: &str) -> Result<String, String> {
    let rest = find_json_value(text, key)?;
    let stripped = rest
        .strip_prefix('"')
        .ok_or_else(|| format!("expected string value for `{key}` in binning.json"))?;
    let end = stripped
        .find('"')
        .ok_or_else(|| format!("unterminated string value for `{key}` in binning.json"))?;
    Ok(stripped[..end].to_string())
}

fn json_token<'a>(text: &'a str, key: &str) -> Result<&'a str, String> {
    let rest = find_json_value(text, key)?;
    let end = rest
        .find([',', '}', '\n', '\r', ' ', '\t'])
        .unwrap_or(rest.len());
    Ok(&rest[..end])
}

fn json_u64(text: &str, key: &str) -> Result<u64, String> {
    json_token(text, key)?
        .parse::<u64>()
        .map_err(|e| format!("parse u64 `{key}`: {e}"))
}

fn json_f64(text: &str, key: &str) -> Result<f64, String> {
    json_token(text, key)?
        .parse::<f64>()
        .map_err(|e| format!("parse f64 `{key}`: {e}"))
}

// ---------------------------------------------------------------------------
// Primitive LE I/O helpers
// ---------------------------------------------------------------------------

fn write_u16(w: &mut impl Write, v: u16) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn write_u32(w: &mut impl Write, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn write_f32(w: &mut impl Write, v: f32) -> Result<(), String> {
    w.write_all(&v.to_bits().to_le_bytes())
        .map_err(|e| e.to_string())
}

fn read_u16(r: &mut impl Read) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32(r: &mut impl Read) -> Result<f32, String> {
    Ok(f32::from_bits(read_u32(r)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shd_contract::frame_events;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn binnevt1_vision_roundtrip_and_prefix_guard() {
        let dir = std::env::temp_dir().join(format!("binn_evt1_vis_{}", std::process::id()));
        let path = dir.join("train.events");
        let header = EventStreamHeader {
            modality: EventModality::Vision2D,
            width: 34,
            height: 34,
            polarities: 2,
            n_classes: 10,
            n_samples: 2,
        };
        let samples = vec![
            EventSample {
                label: 3,
                events: vec![
                    EventRecord::Vision(VisionEvent {
                        time_us: 1_000,
                        x: 4,
                        y: 5,
                        polarity: 1,
                    }),
                    EventRecord::Vision(VisionEvent {
                        time_us: 1_000,
                        x: 4,
                        y: 5,
                        polarity: 1,
                    }),
                ],
            },
            EventSample {
                label: 7,
                events: vec![EventRecord::Vision(VisionEvent {
                    time_us: 250_000,
                    x: 33,
                    y: 33,
                    polarity: 0,
                })],
            },
        ];

        write_binnevt1(&path, header, &samples).unwrap();
        assert_eq!(read_binnevt1_count(&path).unwrap(), 2);
        let (hdr, loaded) = read_binnevt1(&path, None).unwrap();
        assert_eq!(hdr, header);
        assert_eq!(loaded, samples);

        let (_, prefix) = read_binnevt1(&path, Some(1)).unwrap();
        assert_eq!(prefix.len(), 1);
        assert_eq!(prefix[0], samples[0]);
        assert!(read_binnevt1(&path, Some(3)).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn binnevt1_audio_matches_shd_framing_fingerprint() {
        let shd = ShdEventSample {
            label: 5,
            events: vec![
                ShdEvent {
                    time_s: 0.10,
                    channel: 0,
                },
                ShdEvent {
                    time_s: 0.10,
                    channel: 1,
                },
                ShdEvent {
                    time_s: 0.55,
                    channel: 699,
                },
            ],
        };
        let contract = ShdEventContract::fixed(100).unwrap();
        let legacy_framed = frame_events(&shd, contract, FrequencyGeometry::AdjacentSum5);
        let unified = EventSample::from_shd(&shd);
        let unified_framed = frame_event_sample(
            &unified,
            TemporalFraming::from_shd_contract(contract),
            FramingGeometry::Frequency(FrequencyGeometry::AdjacentSum5),
        );
        assert_eq!(legacy_framed.fingerprint(), unified_framed.fingerprint());
        assert_eq!(unified_framed.retained_events, 3);
    }

    #[test]
    fn spatial_geometry_pooling_preserves_counts() {
        assert_eq!(SpatialGeometry::NmnistFull.n_inputs(), 34 * 34 * 2);
        assert_eq!(SpatialGeometry::NmnistPooled17.n_inputs(), 17 * 17 * 2);
        assert_eq!(SpatialGeometry::DvsGesturePooled32.n_inputs(), 32 * 32 * 2);
        assert_eq!(SpatialGeometry::DvsGesturePooled16.n_inputs(), 16 * 16 * 2);

        let sample = EventSample {
            label: 2,
            events: vec![
                EventRecord::Vision(VisionEvent {
                    time_us: 10_000,
                    x: 0,
                    y: 0,
                    polarity: 0,
                }),
                EventRecord::Vision(VisionEvent {
                    time_us: 10_500,
                    x: 1,
                    y: 1,
                    polarity: 0,
                }),
                EventRecord::Vision(VisionEvent {
                    time_us: 50_000,
                    x: 33,
                    y: 33,
                    polarity: 1,
                }),
            ],
        };
        let framed = frame_event_sample(
            &sample,
            TemporalFraming::FixedWindow {
                frames: 10,
                duration_ms: 300.0,
            },
            FramingGeometry::Spatial(SpatialGeometry::NmnistPooled17),
        );
        assert_eq!(framed.n_inputs, 578);
        assert_eq!(framed.retained_events, 3);
        // Both (0,0,p=0) and (1,1,p=0) pool to channel 0 in frame 0 => count 2.0.
        assert_eq!(framed.frames[0].values, vec![(0, 2.0)]);
        // Deterministic fingerprint.
        let framed2 = frame_event_sample(
            &sample,
            TemporalFraming::FixedWindow {
                frames: 10,
                duration_ms: 300.0,
            },
            FramingGeometry::Spatial(SpatialGeometry::NmnistPooled17),
        );
        assert_eq!(framed.fingerprint(), framed2.fingerprint());
    }

    #[test]
    fn dvssbj1_subject_sidecar_roundtrip_and_trailing_byte_guard() {
        let path =
            std::env::temp_dir().join(format!("binn_dvssbj1_{}.subjects", std::process::id()));
        let subjects = vec![1u16, 2, 23, 24, 29];
        write_subject_sidecar(&path, &subjects).unwrap();
        assert_eq!(read_subject_sidecar(&path).unwrap(), subjects);

        // Appending a trailing byte must be rejected.
        let mut raw = fs::read(&path).unwrap();
        raw.push(0xFF);
        fs::write(&path, raw).unwrap();
        assert!(read_subject_sidecar(&path).is_err());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn binning_manifest_roundtrip_and_digest_verification() {
        let dir = std::env::temp_dir().join(format!("binn_manifest_{}", std::process::id()));
        let header = EventStreamHeader {
            modality: EventModality::Vision2D,
            width: 34,
            height: 34,
            polarities: 2,
            n_classes: 10,
            n_samples: 1,
        };
        let train = vec![EventSample {
            label: 0,
            events: vec![EventRecord::Vision(VisionEvent {
                time_us: 120_000,
                x: 10,
                y: 12,
                polarity: 1,
            })],
        }];
        let test = vec![EventSample {
            label: 1,
            events: vec![EventRecord::Vision(VisionEvent {
                time_us: 180_000,
                x: 20,
                y: 22,
                polarity: 0,
            })],
        }];
        write_binnevt1(&dir.join("train.events"), header, &train).unwrap();
        write_binnevt1(&dir.join("test.events"), header, &test).unwrap();

        let manifest = BinningManifest {
            schema: BINNING_MANIFEST_SCHEMA.into(),
            dataset: "nmnist".into(),
            modality: EventModality::Vision2D,
            sensor_width: 34,
            sensor_height: 34,
            polarities: 2,
            n_classes: 10,
            train_horizon_s: 0.12,
            test_horizon_s: 0.18,
            shared_horizon_s: 0.18,
            pool_x: 2,
            pool_y: 2,
            n_train: 1,
            n_test: 1,
            train_sha256: sha256_file_hex(&dir.join("train.events")).unwrap(),
            test_sha256: sha256_file_hex(&dir.join("test.events")).unwrap(),
        };
        write_binning_manifest(&dir, &manifest).unwrap();
        let verified = verify_binning_manifest(&dir).unwrap();
        assert_eq!(verified.dataset, "nmnist");
        assert_eq!(verified.shared_horizon_s, 0.18);

        let _ = fs::remove_dir_all(&dir);
    }
}
