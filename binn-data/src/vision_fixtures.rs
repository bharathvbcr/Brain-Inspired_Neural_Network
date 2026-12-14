//! Deterministic CI smoke fixtures, ChaCha12 synthesis helpers, and on-disk
//! `BINNEVT1` split loaders for N-MNIST and DVS128 Gesture (plus SHD event fixtures).
//!
//! GC3 compliance: all synthesis uses [`binn_core::Rng`] (ChaCha12).
//! GC4 compliance: fixed passthrough loaders only — no `train` or `fit` methods.

use std::fs;
use std::path::{Path, PathBuf};

use binn_core::Rng;

use crate::event_cache::{
    read_binnevt1, read_subject_sidecar, sha256_file_hex, split_horizon_s, verify_binning_manifest,
    write_binnevt1, write_binning_manifest, write_subject_sidecar, AudioEvent, BinningManifest,
    EventModality, EventRecord, EventSample, EventSplit, EventStreamHeader, VisionEvent,
    BINNING_MANIFEST_SCHEMA,
};
use crate::shd::{SHD_N_CLASSES, SHD_N_IN};

/// Canonical N-MNIST sensor constants.
pub const NMNIST_WIDTH: u16 = 34;
pub const NMNIST_HEIGHT: u16 = 34;
pub const NMNIST_POLARITIES: u8 = 2;
pub const NMNIST_N_CLASSES: usize = 10;
pub const NMNIST_CHANCE: f32 = 1.0 / 10.0;
pub const NMNIST_DEFAULT_DURATION_MS: f32 = 300.0;
pub const NMNIST_OFFICIAL_TRAIN_SAMPLES: usize = 60_000;
pub const NMNIST_OFFICIAL_TEST_SAMPLES: usize = 10_000;

/// Canonical DVS128 Gesture sensor constants.
pub const DVS_GESTURE_WIDTH: u16 = 128;
pub const DVS_GESTURE_HEIGHT: u16 = 128;
pub const DVS_GESTURE_POLARITIES: u8 = 2;
pub const DVS_GESTURE_N_CLASSES: usize = 11;
pub const DVS_GESTURE_CHANCE: f32 = 1.0 / 11.0;
pub const DVS_GESTURE_DEFAULT_DURATION_MS: f32 = 1_500.0;
pub const DVS_GESTURE_TRAIN_SUBJECTS: usize = 23;
pub const DVS_GESTURE_TEST_SUBJECTS: usize = 6;

/// Default N-MNIST cache directory (`$BINN_NMNIST_DIR` or `data/nmnist`).
pub fn default_nmnist_dir() -> PathBuf {
    if let Ok(p) = std::env::var("BINN_NMNIST_DIR") {
        return PathBuf::from(p);
    }
    PathBuf::from("data/nmnist")
}

/// Default DVS128 Gesture cache directory (`$BINN_DVS_GESTURE_DIR` or `data/dvs_gesture`).
pub fn default_dvs_gesture_dir() -> PathBuf {
    if let Ok(p) = std::env::var("BINN_DVS_GESTURE_DIR") {
        return PathBuf::from(p);
    }
    PathBuf::from("data/dvs_gesture")
}

/// Deterministic ChaCha12 in-memory N-MNIST fixture (`34x34x2`, 10 classes).
///
/// Generates class-conditioned spatio-temporal event clusters across 300 ms so
/// CI smoke tests verify both deterministic framing and above-chance learning.
pub fn synthesize_nmnist_fixture(n_train: usize, n_test: usize, seed: u64) -> EventSplit {
    let mut rng = Rng::new(seed ^ 0x4E4D_4E15_7000_0001);
    let header = EventStreamHeader {
        modality: EventModality::Vision2D,
        width: NMNIST_WIDTH,
        height: NMNIST_HEIGHT,
        polarities: NMNIST_POLARITIES,
        n_classes: NMNIST_N_CLASSES as u16,
        n_samples: n_train as u32,
    };
    let train = synth_vision_samples(
        &mut rng,
        n_train,
        NMNIST_N_CLASSES,
        NMNIST_WIDTH,
        NMNIST_HEIGHT,
        300_000,
        96,
    );
    let test = synth_vision_samples(
        &mut rng,
        n_test,
        NMNIST_N_CLASSES,
        NMNIST_WIDTH,
        NMNIST_HEIGHT,
        300_000,
        96,
    );
    EventSplit {
        dataset: "nmnist".into(),
        header,
        train,
        test,
        train_subjects: None,
        test_subjects: None,
        manifest: None,
        fixture: true,
    }
}

/// Deterministic ChaCha12 in-memory DVS128 Gesture fixture (`128x128x2`, 11 classes)
/// with positional subject IDs (1..=23 train, 24..=29 test).
pub fn synthesize_dvs_gesture_fixture(n_train: usize, n_test: usize, seed: u64) -> EventSplit {
    let mut rng = Rng::new(seed ^ 0xD051_2800_6E57_0001);
    let header = EventStreamHeader {
        modality: EventModality::Vision2D,
        width: DVS_GESTURE_WIDTH,
        height: DVS_GESTURE_HEIGHT,
        polarities: DVS_GESTURE_POLARITIES,
        n_classes: DVS_GESTURE_N_CLASSES as u16,
        n_samples: n_train as u32,
    };
    let train = synth_vision_samples(
        &mut rng,
        n_train,
        DVS_GESTURE_N_CLASSES,
        DVS_GESTURE_WIDTH,
        DVS_GESTURE_HEIGHT,
        1_500_000,
        32,
    );
    let test = synth_vision_samples(
        &mut rng,
        n_test,
        DVS_GESTURE_N_CLASSES,
        DVS_GESTURE_WIDTH,
        DVS_GESTURE_HEIGHT,
        1_500_000,
        32,
    );
    let train_subjects: Vec<u16> = (0..n_train)
        .map(|i| (i % DVS_GESTURE_TRAIN_SUBJECTS + 1) as u16)
        .collect();
    let test_subjects: Vec<u16> = (0..n_test)
        .map(|i| (DVS_GESTURE_TRAIN_SUBJECTS + 1 + (i % DVS_GESTURE_TEST_SUBJECTS)) as u16)
        .collect();
    EventSplit {
        dataset: "dvs_gesture".into(),
        header,
        train,
        test,
        train_subjects: Some(train_subjects),
        test_subjects: Some(test_subjects),
        manifest: None,
        fixture: true,
    }
}

/// Deterministic ChaCha12 in-memory SHD `BINNEVT1` audio fixture (`700` channels, 20 classes).
pub fn synthesize_shd_event_fixture(n_train: usize, n_test: usize, seed: u64) -> EventSplit {
    let mut rng = Rng::new(seed ^ 0x54D0_E0E7_0000_0001);
    let header = EventStreamHeader {
        modality: EventModality::Audio1D,
        width: SHD_N_IN as u16,
        height: 1,
        polarities: 1,
        n_classes: SHD_N_CLASSES as u16,
        n_samples: n_train as u32,
    };
    let mut mk = |n: usize| -> Vec<EventSample> {
        (0..n)
            .map(|idx| {
                let label = (idx % SHD_N_CLASSES) as u32;
                let base_ch = (label as usize * 35) % SHD_N_IN;
                let mut events = Vec::with_capacity(28);
                for k in 0..28 {
                    let jitter_ch = rng.gen_index(12);
                    let channel = ((base_ch + jitter_ch) % SHD_N_IN) as u16;
                    let phase =
                        ((label as f32 * 0.04) + (k as f32 / 28.0) * 0.85) + rng.next_f32() * 0.02;
                    let time_s = phase.clamp(0.0, 1.39);
                    events.push(EventRecord::Audio(AudioEvent { time_s, channel }));
                }
                events.sort_by(|a, b| a.time_s().total_cmp(&b.time_s()));
                EventSample { label, events }
            })
            .collect()
    };
    let train = mk(n_train);
    let test = mk(n_test);
    EventSplit {
        dataset: "shd".into(),
        header,
        train,
        test,
        train_subjects: None,
        test_subjects: None,
        manifest: None,
        fixture: true,
    }
}

fn synth_vision_samples(
    rng: &mut Rng,
    n: usize,
    n_classes: usize,
    width: u16,
    height: u16,
    duration_us: u32,
    events_per_sample: usize,
) -> Vec<EventSample> {
    let w = width as usize;
    let h = height as usize;
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let label = (idx % n_classes) as u32;
        // Distinct spatial patch and polarity signature per class.
        let cx = ((label as usize * 3 + 1) * w / (n_classes * 3 + 2)).clamp(2, w - 3);
        let cy = ((label as usize * 5 + 2) * h / (n_classes * 5 + 3)).clamp(2, h - 3);
        let dominant_pol = (label % 2) as u8;
        let mut events = Vec::with_capacity(events_per_sample);
        for k in 0..events_per_sample {
            let dx = rng.gen_index(5) as isize - 2;
            let dy = rng.gen_index(5) as isize - 2;
            let x = (cx as isize + dx).clamp(0, (w - 1) as isize) as u16;
            let y = (cy as isize + dy).clamp(0, (h - 1) as isize) as u16;
            let polarity = if rng.next_f32() < 0.85 {
                dominant_pol
            } else {
                1 - dominant_pol
            };
            let base_t = ((k as u64 * duration_us as u64) / events_per_sample as u64) as u32;
            let jitter_t = rng.gen_index((duration_us as usize / events_per_sample).max(1)) as u32;
            let time_us = base_t.saturating_add(jitter_t).min(duration_us - 1);
            events.push(EventRecord::Vision(VisionEvent {
                time_us,
                x,
                y,
                polarity,
            }));
        }
        events.sort_by_key(|e| match *e {
            EventRecord::Vision(v) => v.time_us,
            EventRecord::Audio(_) => 0,
        });
        out.push(EventSample { label, events });
    }
    out
}

/// Write an [`EventSplit`] to `dir/{train,test}.events`, optional subject sidecars,
/// `binning.json` provenance manifest, and optional `FIXTURE` marker.
pub fn write_event_split_with_manifest(
    dir: &Path,
    split: &EventSplit,
    pool_x: u16,
    pool_y: u16,
) -> Result<BinningManifest, String> {
    fs::create_dir_all(dir).map_err(|e| format!("create dir {}: {e}", dir.display()))?;
    let train_path = dir.join("train.events");
    let test_path = dir.join("test.events");

    let mut train_hdr = split.header;
    train_hdr.n_samples = split.train.len() as u32;
    let mut test_hdr = split.header;
    test_hdr.n_samples = split.test.len() as u32;

    write_binnevt1(&train_path, train_hdr, &split.train)?;
    write_binnevt1(&test_path, test_hdr, &split.test)?;

    if let Some(ref subjects) = split.train_subjects {
        if subjects.len() != split.train.len() {
            return Err("train_subjects length does not match train samples".into());
        }
        write_subject_sidecar(&dir.join("train.subjects"), subjects)?;
    }
    if let Some(ref subjects) = split.test_subjects {
        if subjects.len() != split.test.len() {
            return Err("test_subjects length does not match test samples".into());
        }
        write_subject_sidecar(&dir.join("test.subjects"), subjects)?;
    }

    let train_h = split_horizon_s(&split.train);
    let test_h = split_horizon_s(&split.test);
    let shared_h = train_h.max(test_h);

    let manifest = BinningManifest {
        schema: BINNING_MANIFEST_SCHEMA.into(),
        dataset: split.dataset.clone(),
        modality: split.header.modality,
        sensor_width: split.header.width,
        sensor_height: split.header.height,
        polarities: split.header.polarities,
        n_classes: split.header.n_classes,
        train_horizon_s: train_h,
        test_horizon_s: test_h,
        shared_horizon_s: shared_h,
        pool_x,
        pool_y,
        n_train: split.train.len(),
        n_test: split.test.len(),
        train_sha256: sha256_file_hex(&train_path)?,
        test_sha256: sha256_file_hex(&test_path)?,
    };
    write_binning_manifest(dir, &manifest)?;

    if split.fixture {
        fs::write(dir.join("FIXTURE"), b"ci-fixture\n")
            .map_err(|e| format!("write FIXTURE marker: {e}"))?;
    }
    Ok(manifest)
}

/// Load a `BINNEVT1` split from `dir/{train,test}.events`.
///
/// Non-fixture caches MUST carry a valid `binning.json` manifest whose SHA-256
/// digests, headers, and shared horizon verify cleanly.
pub fn load_event_split(
    dir: &Path,
    dataset: &str,
    max_train: Option<usize>,
    max_test: Option<usize>,
) -> Result<EventSplit, String> {
    let train_path = dir.join("train.events");
    let test_path = dir.join("test.events");
    if !train_path.is_file() || !test_path.is_file() {
        return Err(format!(
            "{dataset} BINNEVT1 cache not found under {} (expected train.events + test.events)",
            dir.display()
        ));
    }
    let fixture =
        dir.join("FIXTURE").is_file() || dir.file_name().is_some_and(|name| name == "fixture");

    let manifest = if dir.join("binning.json").is_file() {
        Some(verify_binning_manifest(dir)?)
    } else if fixture {
        None
    } else {
        return Err(format!(
            "non-fixture {dataset} cache at {} is missing required binning.json provenance manifest",
            dir.display()
        ));
    };

    let (train_hdr, train) = read_binnevt1(&train_path, max_train)?;
    let (test_hdr, test) = read_binnevt1(&test_path, max_test)?;
    if train_hdr.modality != test_hdr.modality
        || train_hdr.width != test_hdr.width
        || train_hdr.height != test_hdr.height
        || train_hdr.polarities != test_hdr.polarities
        || train_hdr.n_classes != test_hdr.n_classes
    {
        return Err(format!(
            "{dataset} train.events and test.events headers disagree under {}",
            dir.display()
        ));
    }

    let train_subjects = load_optional_subjects(
        &dir.join("train.subjects"),
        train_hdr.n_samples as usize,
        train.len(),
    )?;
    let test_subjects = load_optional_subjects(
        &dir.join("test.subjects"),
        test_hdr.n_samples as usize,
        test.len(),
    )?;

    Ok(EventSplit {
        dataset: dataset.into(),
        header: train_hdr,
        train,
        test,
        train_subjects,
        test_subjects,
        manifest,
        fixture,
    })
}

fn load_optional_subjects(
    path: &Path,
    full_file_samples: usize,
    loaded_len: usize,
) -> Result<Option<Vec<u16>>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let mut subjects = read_subject_sidecar(path)?;
    if subjects.len() != full_file_samples {
        return Err(format!(
            "subject sidecar {} has {} entries, but cache declares {} samples",
            path.display(),
            subjects.len(),
            full_file_samples
        ));
    }
    subjects.truncate(loaded_len);
    Ok(Some(subjects))
}

/// Load a cached N-MNIST `BINNEVT1` split from `dir`.
pub fn load_nmnist_split(
    dir: &Path,
    max_train: Option<usize>,
    max_test: Option<usize>,
) -> Result<EventSplit, String> {
    load_event_split(dir, "nmnist", max_train, max_test)
}

/// Load a cached DVS128 Gesture `BINNEVT1` split from `dir`.
pub fn load_dvs_gesture_split(
    dir: &Path,
    max_train: Option<usize>,
    max_test: Option<usize>,
) -> Result<EventSplit, String> {
    load_event_split(dir, "dvs_gesture", max_train, max_test)
}

/// Load the tracked N-MNIST CI fixture (`data/nmnist/fixture/`) or fall back to
/// deterministic ChaCha12 in-memory synthesis.
pub fn load_nmnist_fixture() -> Result<EventSplit, String> {
    let candidates = [
        PathBuf::from("data/nmnist/fixture"),
        PathBuf::from("binn/data/nmnist/fixture"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/nmnist/fixture"),
    ];
    for dir in &candidates {
        if dir.join("train.events").is_file() && dir.join("test.events").is_file() {
            let mut split = load_nmnist_split(dir, None, None)?;
            split.fixture = true;
            return Ok(split);
        }
    }
    Ok(synthesize_nmnist_fixture(40, 20, 0x4E4D_F187))
}

/// Load the tracked DVS128 Gesture CI fixture (`data/dvs_gesture/fixture/`) or
/// fall back to deterministic ChaCha12 in-memory synthesis.
pub fn load_dvs_gesture_fixture() -> Result<EventSplit, String> {
    let candidates = [
        PathBuf::from("data/dvs_gesture/fixture"),
        PathBuf::from("binn/data/dvs_gesture/fixture"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/dvs_gesture/fixture"),
    ];
    for dir in &candidates {
        if dir.join("train.events").is_file() && dir.join("test.events").is_file() {
            let mut split = load_dvs_gesture_split(dir, None, None)?;
            split.fixture = true;
            return Ok(split);
        }
    }
    Ok(synthesize_dvs_gesture_fixture(44, 22, 0xD051_F187))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event_cache::{
        frame_event_sample, FramingGeometry, SpatialGeometry, TemporalFraming,
    };

    #[test]
    fn nmnist_synthesis_is_bit_deterministic_per_seed() {
        let a = synthesize_nmnist_fixture(20, 10, 0xCAFE_0001);
        let b = synthesize_nmnist_fixture(20, 10, 0xCAFE_0001);
        assert_eq!(a, b);
        let c = synthesize_nmnist_fixture(20, 10, 0xCAFE_0002);
        assert_ne!(a.train, c.train);
    }

    #[test]
    fn dvs_gesture_synthesis_respects_official_23_6_subject_split() {
        let split = synthesize_dvs_gesture_fixture(44, 22, 0xBEEF_0001);
        let train_s = split.train_subjects.as_ref().unwrap();
        let test_s = split.test_subjects.as_ref().unwrap();
        assert!(train_s.iter().all(|&s| (1..=23).contains(&s)));
        assert!(test_s.iter().all(|&s| (24..=29).contains(&s)));
        assert_eq!(split.header.n_classes, 11);
    }

    #[test]
    fn non_fixture_cache_without_binning_json_is_rejected() {
        let dir = std::env::temp_dir().join(format!("binn_no_manifest_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut split = synthesize_nmnist_fixture(4, 2, 7);
        split.fixture = false;
        write_event_split_with_manifest(&dir, &split, 2, 2).unwrap();
        fs::remove_file(dir.join("binning.json")).unwrap();

        let err = load_nmnist_split(&dir, None, None).unwrap_err();
        assert!(err.contains("binning.json"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fixtures_load_and_frame_deterministically() {
        let nmnist = load_nmnist_fixture().unwrap();
        assert!(nmnist.fixture);
        assert!(!nmnist.train.is_empty());
        let f1 = frame_event_sample(
            &nmnist.train[0],
            TemporalFraming::FixedWindow {
                frames: 15,
                duration_ms: NMNIST_DEFAULT_DURATION_MS,
            },
            FramingGeometry::Spatial(SpatialGeometry::NmnistPooled17),
        );
        let f2 = frame_event_sample(
            &nmnist.train[0],
            TemporalFraming::FixedWindow {
                frames: 15,
                duration_ms: NMNIST_DEFAULT_DURATION_MS,
            },
            FramingGeometry::Spatial(SpatialGeometry::NmnistPooled17),
        );
        assert_eq!(f1.fingerprint(), f2.fingerprint());

        let dvs = load_dvs_gesture_fixture().unwrap();
        assert!(dvs.fixture);
        assert!(!dvs.train.is_empty());
        assert!(dvs.train_subjects.is_some());
    }
}
