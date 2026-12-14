//! BINN L6 data: synthetic streams, fixed encoders/decoders, metrics (U12).
//!
//! Dependency direction: `binn-data` → `binn-core` only (plan architecture).
//! Encoders/decoders are **fixed** through the crux — no `train`/`fit` (GC4).

pub mod class_incremental;
pub mod credit_depth;
pub mod datasets;
pub mod decoder;
pub mod encoder;
pub mod event_cache;
pub mod metrics;
pub mod shd;
pub mod shd_contract;
pub mod synth;
pub mod temporal_order;
pub mod transfer_bundle;
pub mod vision_fixtures;

pub use class_incremental::{ClassIncConfig, ClassIncExample, ClassIncrementalStream};
pub use credit_depth::{
    compose_target, draw_example, true_transition, CreditDepthConfig, CreditDepthExample,
    CreditDepthTask,
};
pub use datasets::{CoincidenceTask, TemporalClassification};
pub use decoder::{Decoder, LatencyDecoder, PopulationDecoder, Prediction, SpikeLog};
pub use encoder::{CellId, Encoder, LatencyEncoder, PopulationEncoder, Sample, SpikeEvent};
pub use event_cache::{
    frame_event_sample, read_any_event_cache, read_binnevt1, read_binnevt1_count,
    read_binnevt1_header, read_binning_manifest, read_subject_sidecar, sha256_file_hex, sha256_hex,
    split_horizon_s, verify_binning_manifest, write_binnevt1, write_binning_manifest,
    write_subject_sidecar, AudioEvent, BinningManifest, EventModality, EventRecord, EventSample,
    EventSplit, EventStreamHeader, FramedEventSample, FramingGeometry, SpatialGeometry,
    TemporalFraming, VisionEvent, BINNING_MANIFEST_SCHEMA, BINN_EVENT_MAGIC, DVS_SUBJECT_MAGIC,
};
pub use metrics::{ActivityComputeAccount, Metrics, WorkCosts, WorkCounters};
pub use shd::{
    default_shd_dir, load_fixture, load_shd_split, load_shd_split_capped, synthesize_fixture,
    write_split, ShdSample, ShdSplit, SHD_CHANCE, SHD_DEFAULT_T, SHD_N_CLASSES, SHD_N_IN,
};
pub use shd_contract::{
    frame_events, read_event_cache, read_event_cache_count, read_speaker_sidecar, FramedShdSample,
    FrequencyGeometry, ShdEvent, ShdEventContract, ShdEventSample, SparseFrame, SHD_EVENT_MAGIC,
    SHD_FIXED_WINDOW_MS, SHD_PHYSICAL_TAU_MS, SHD_SPEAKER_MAGIC,
};
pub use synth::{SynthConfig, SyntheticStream};
pub use temporal_order::{
    time_shuffle, RateAccessibility, TemporalDifficulty, TemporalOrderExample, TemporalOrderSplit,
    RATE_ACCESSIBLE_MARKER_EVENTS, TEMPORAL_DIFFICULTIES, TEMPORAL_ORDER_CHANCE,
    TEMPORAL_ORDER_N_CLASSES, TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};
pub use transfer_bundle::{TransferBundle, BINNTRF1_MAGIC, BINNTRF1_VERSION};
pub use vision_fixtures::{
    default_dvs_gesture_dir, default_nmnist_dir, load_dvs_gesture_fixture, load_dvs_gesture_split,
    load_event_split, load_nmnist_fixture, load_nmnist_split, synthesize_dvs_gesture_fixture,
    synthesize_nmnist_fixture, synthesize_shd_event_fixture, write_event_split_with_manifest,
    DVS_GESTURE_CHANCE, DVS_GESTURE_DEFAULT_DURATION_MS, DVS_GESTURE_HEIGHT, DVS_GESTURE_N_CLASSES,
    DVS_GESTURE_POLARITIES, DVS_GESTURE_TEST_SUBJECTS, DVS_GESTURE_TRAIN_SUBJECTS,
    DVS_GESTURE_WIDTH, NMNIST_CHANCE, NMNIST_DEFAULT_DURATION_MS, NMNIST_HEIGHT, NMNIST_N_CLASSES,
    NMNIST_OFFICIAL_TEST_SAMPLES, NMNIST_OFFICIAL_TRAIN_SAMPLES, NMNIST_POLARITIES, NMNIST_WIDTH,
};
