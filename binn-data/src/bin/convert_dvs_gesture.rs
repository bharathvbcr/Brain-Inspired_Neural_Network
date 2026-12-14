//! Offline DVS128 Gesture AEDAT 3.1 + `_labels.csv` → `BINNEVT1` converter.
//!
//! Pure Rust with zero external ML dependencies. Optional archive download
//! helpers are gated behind `--features vision-convert`; `--skip-download`
//! converts locally extracted `user01..user29` AEDAT 3.1 files and `_labels.csv`
//! annotations with no network dependencies.
//!
//! Official 29-subject split:
//! - Train: `user01`..=`user23` (23 subjects)
//! - Test:  `user24`..=`user29` (6 subjects)
//! - Classes: 11 gesture classes (`0..10`, mapped from 1-based CSV labels `1..11`)
//! - Emits positional `DVSSBJ1` subject sidecars (`train.subjects`, `test.subjects`).

use std::fs;
use std::path::{Path, PathBuf};

use binn_data::{
    read_subject_sidecar, sha256_file_hex, split_horizon_s, synthesize_dvs_gesture_fixture,
    verify_binning_manifest, write_binnevt1, write_binning_manifest,
    write_event_split_with_manifest, write_subject_sidecar, BinningManifest, EventModality,
    EventRecord, EventSample, EventStreamHeader, VisionEvent, BINNING_MANIFEST_SCHEMA,
    DVS_GESTURE_HEIGHT, DVS_GESTURE_N_CLASSES, DVS_GESTURE_POLARITIES, DVS_GESTURE_TEST_SUBJECTS,
    DVS_GESTURE_TRAIN_SUBJECTS, DVS_GESTURE_WIDTH,
};

const AEDAT31_POLARITY_EVENT_TYPE: u16 = 1;

#[cfg(feature = "vision-convert")]
const DVS_GESTURE_MIRROR_HINT: &str = "https://research.ibm.com/interactive/dvsgesture/";

fn main() {
    if let Err(e) = run(std::env::args().skip(1).collect()) {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}

#[derive(Debug)]
struct Args {
    raw_dir: PathBuf,
    out_dir: PathBuf,
    pool_x: u16,
    pool_y: u16,
    max_train: Option<usize>,
    max_test: Option<usize>,
    skip_download: bool,
    write_fixture: bool,
    #[cfg(feature = "vision-convert")]
    download_url: Option<String>,
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut raw_dir = PathBuf::from("data/dvs_gesture/raw");
    let mut out_dir = PathBuf::from("data/dvs_gesture");
    let mut pool_x = 4u16;
    let mut pool_y = 4u16;
    let mut max_train = None;
    let mut max_test = None;
    let mut skip_download = false;
    let mut write_fixture = false;
    #[cfg(feature = "vision-convert")]
    let mut download_url = None;

    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--raw-dir" => {
                i += 1;
                raw_dir = PathBuf::from(argv.get(i).ok_or("--raw-dir needs value")?);
            }
            "--out-dir" | "--cache-dir" => {
                i += 1;
                out_dir = PathBuf::from(argv.get(i).ok_or("--out-dir needs value")?);
            }
            "--pool-x" => {
                i += 1;
                pool_x = argv
                    .get(i)
                    .ok_or("--pool-x needs value")?
                    .parse()
                    .map_err(|e| format!("--pool-x: {e}"))?;
            }
            "--pool-y" => {
                i += 1;
                pool_y = argv
                    .get(i)
                    .ok_or("--pool-y needs value")?
                    .parse()
                    .map_err(|e| format!("--pool-y: {e}"))?;
            }
            "--max-train" => {
                i += 1;
                max_train = Some(
                    argv.get(i)
                        .ok_or("--max-train needs value")?
                        .parse()
                        .map_err(|e| format!("--max-train: {e}"))?,
                );
            }
            "--max-test" => {
                i += 1;
                max_test = Some(
                    argv.get(i)
                        .ok_or("--max-test needs value")?
                        .parse()
                        .map_err(|e| format!("--max-test: {e}"))?,
                );
            }
            "--skip-download" => skip_download = true,
            "--write-fixture" => write_fixture = true,
            #[cfg(feature = "vision-convert")]
            "--download-url" => {
                i += 1;
                download_url = Some(argv.get(i).ok_or("--download-url needs value")?.clone());
            }
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }

    Ok(Args {
        raw_dir,
        out_dir,
        pool_x: pool_x.max(1),
        pool_y: pool_y.max(1),
        max_train,
        max_test,
        skip_download,
        write_fixture,
        #[cfg(feature = "vision-convert")]
        download_url,
    })
}

fn print_help() {
    eprintln!(
        "convert-dvs-gesture — DVS128 Gesture AEDAT 3.1 + _labels.csv → BINNEVT1 + DVSSBJ1\n\n\
         Options:\n\
           --raw-dir DIR       directory containing userXX_*.aedat and userXX_*_labels.csv\n\
           --out-dir DIR       output BINNEVT1 directory (default: data/dvs_gesture)\n\
           --pool-x N          default spatial pool X recorded in binning.json (default: 4)\n\
           --pool-y N          default spatial pool Y recorded in binning.json (default: 4)\n\
           --max-train N       optional train sample cap\n\
           --max-test N        optional test sample cap\n\
           --skip-download     convert local extracted files without network access\n\
           --write-fixture     write deterministic CI smoke fixture to --out-dir\n"
    );
}

fn run(argv: Vec<String>) -> Result<(), String> {
    let args = parse_args(&argv)?;
    if args.write_fixture {
        let split = synthesize_dvs_gesture_fixture(44, 22, 0xD051_F187);
        let manifest =
            write_event_split_with_manifest(&args.out_dir, &split, args.pool_x, args.pool_y)?;
        println!(
            "wrote DVS128 Gesture CI fixture to {} ({} train / {} test, shared horizon {:.6}s)",
            args.out_dir.display(),
            manifest.n_train,
            manifest.n_test,
            manifest.shared_horizon_s
        );
        return Ok(());
    }

    if !args.skip_download {
        maybe_download_archive(&args)?;
    }

    let manifest = convert_dvs_gesture_dataset(
        &args.raw_dir,
        &args.out_dir,
        args.pool_x,
        args.pool_y,
        args.max_train,
        args.max_test,
    )?;
    println!(
        "OK: wrote DVS128 Gesture BINNEVT1 ({} train / {} test; {}/{} subjects); \
         shared horizon={:.6}s",
        manifest.n_train,
        manifest.n_test,
        DVS_GESTURE_TRAIN_SUBJECTS,
        DVS_GESTURE_TEST_SUBJECTS,
        manifest.shared_horizon_s
    );
    Ok(())
}

#[cfg(feature = "vision-convert")]
fn maybe_download_archive(args: &Args) -> Result<(), String> {
    if args.raw_dir.is_dir() && has_aedat_files(&args.raw_dir) {
        return Ok(());
    }
    let Some(ref url) = args.download_url else {
        return Err(format!(
            "DVS128 Gesture AEDAT 3.1 files not found under {}. Download from {} and extract \
             userXX_*.aedat + userXX_*_labels.csv, or pass --download-url <url> / --skip-download.",
            args.raw_dir.display(),
            DVS_GESTURE_MIRROR_HINT
        ));
    };
    fs::create_dir_all(&args.raw_dir).map_err(|e| e.to_string())?;
    let archive_path = args.raw_dir.join("dvs_gesture_download.tar.gz");
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(30))
        .timeout_read(std::time::Duration::from_secs(300))
        .user_agent("binn-dvs-gesture-convert/1.0")
        .build();
    let resp = agent.get(url).call().map_err(|e| e.to_string())?;
    let mut reader = resp.into_reader();
    let mut out = fs::File::create(&archive_path).map_err(|e| e.to_string())?;
    std::io::copy(&mut reader, &mut out).map_err(|e| e.to_string())?;
    Err(format!(
        "downloaded archive to {}; extract .aedat and _labels.csv files into {} and re-run with --skip-download",
        archive_path.display(),
        args.raw_dir.display()
    ))
}

#[cfg(not(feature = "vision-convert"))]
fn maybe_download_archive(args: &Args) -> Result<(), String> {
    if args.raw_dir.is_dir() && has_aedat_files(&args.raw_dir) {
        return Ok(());
    }
    Err(format!(
        "DVS128 Gesture AEDAT 3.1 files not found under {} (rebuild with --features vision-convert \
         for download helpers, or extract files and pass --skip-download)",
        args.raw_dir.display()
    ))
}

fn has_aedat_files(dir: &Path) -> bool {
    fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .any(|e| e.path().extension().and_then(|s| s.to_str()) == Some("aedat"))
}

/// One labeled temporal window from a DVS128 Gesture `*_labels.csv` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GestureLabelSpan {
    /// Zero-based class ID in `0..11`.
    pub label: u32,
    pub start_us: u64,
    pub end_us: u64,
}

/// Parse a DVS128 Gesture `*_labels.csv` file (`class,startTime_usec,endTime_usec`).
pub fn parse_labels_csv(text: &str) -> Result<Vec<GestureLabelSpan>, String> {
    let mut spans = Vec::new();
    for (lineno, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("class") || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() < 3 {
            return Err(format!(
                "labels CSV line {} has fewer than 3 columns",
                lineno + 1
            ));
        }
        let raw_class: u32 = cols[0]
            .parse()
            .map_err(|e| format!("CSV line {} class: {e}", lineno + 1))?;
        if raw_class == 0 || raw_class as usize > DVS_GESTURE_N_CLASSES {
            return Err(format!(
                "CSV line {} class {raw_class} outside 1..={DVS_GESTURE_N_CLASSES}",
                lineno + 1
            ));
        }
        let start_us: u64 = cols[1]
            .parse()
            .map_err(|e| format!("CSV line {} startTime_usec: {e}", lineno + 1))?;
        let end_us: u64 = cols[2]
            .parse()
            .map_err(|e| format!("CSV line {} endTime_usec: {e}", lineno + 1))?;
        if end_us < start_us {
            return Err(format!(
                "CSV line {} end_us {end_us} < start_us {start_us}",
                lineno + 1
            ));
        }
        spans.push(GestureLabelSpan {
            label: raw_class - 1,
            start_us,
            end_us,
        });
    }
    Ok(spans)
}

/// Parse raw AEDAT 3.1 polarity events (`eventType == 1`).
///
/// Header lines begin with `#` and end with `#!END-HEADER` (or first non-`#` byte).
/// Each binary packet has a 28-byte little-endian header:
/// - `event_type: u16`, `event_source: u16`, `event_size: u32`, `event_ts_offset: u32`,
///   `event_ts_overflow: u32`, `event_capacity: u32`, `event_number: u32`, `event_valid: u32`.
///
/// Polarity events are 8 bytes: `(data: u32, timestamp: u32)` with:
/// - `valid = data & 1`
/// - `polarity = ((data >> 1) & 1) as u8`
/// - `y = ((data >> 2) & 0x7fff) as u16`
/// - `x = ((data >> 17) & 0x7fff) as u16`
pub fn parse_aedat31_polarity(bytes: &[u8]) -> Result<Vec<(u64, u16, u16, u8)>, String> {
    let mut offset = 0usize;
    while offset < bytes.len() && bytes[offset] == b'#' {
        let line_end = bytes[offset..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|p| offset + p + 1)
            .unwrap_or(bytes.len());
        let line = std::str::from_utf8(&bytes[offset..line_end]).unwrap_or("");
        offset = line_end;
        if line.starts_with("#!END-HEADER") {
            break;
        }
    }

    let mut events = Vec::new();
    while offset + 28 <= bytes.len() {
        let event_type = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
        let event_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let ts_overflow = u32::from_le_bytes([
            bytes[offset + 12],
            bytes[offset + 13],
            bytes[offset + 14],
            bytes[offset + 15],
        ]) as u64;
        let event_number = u32::from_le_bytes([
            bytes[offset + 20],
            bytes[offset + 21],
            bytes[offset + 22],
            bytes[offset + 23],
        ]) as usize;
        offset += 28;

        let payload_bytes = event_number
            .checked_mul(event_size)
            .ok_or_else(|| "AEDAT 3.1 packet size overflow".to_string())?;
        if offset + payload_bytes > bytes.len() {
            return Err("truncated AEDAT 3.1 packet payload".into());
        }

        if event_type == AEDAT31_POLARITY_EVENT_TYPE && event_size >= 8 {
            let overflow_shift = ts_overflow << 31;
            for i in 0..event_number {
                let base = offset + i * event_size;
                let data = u32::from_le_bytes([
                    bytes[base],
                    bytes[base + 1],
                    bytes[base + 2],
                    bytes[base + 3],
                ]);
                let ts = u32::from_le_bytes([
                    bytes[base + 4],
                    bytes[base + 5],
                    bytes[base + 6],
                    bytes[base + 7],
                ]) as u64;
                if (data & 1) == 0 {
                    continue;
                }
                let polarity = ((data >> 1) & 1) as u8;
                let y = ((data >> 2) & 0x7fff) as u16;
                let x = ((data >> 17) & 0x7fff) as u16;
                if x < DVS_GESTURE_WIDTH && y < DVS_GESTURE_HEIGHT {
                    events.push((overflow_shift + ts, x, y, polarity));
                }
            }
        }
        offset += payload_bytes;
    }
    Ok(events)
}

/// Extract subject ID (1..=29) from a DVS128 Gesture filename prefix `userXX_...`.
pub fn parse_subject_id(path: &Path) -> Result<u16, String> {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid UTF-8 filename: {}", path.display()))?;
    let rest = stem
        .strip_prefix("user")
        .ok_or_else(|| format!("expected `userXX_...` filename, got `{stem}`"))?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let id: u16 = digits
        .parse()
        .map_err(|e| format!("parse subject id from `{stem}`: {e}"))?;
    if !(1..=29).contains(&id) {
        return Err(format!("subject id {id} outside official 1..=29 range"));
    }
    Ok(id)
}

/// Convert extracted DVS128 Gesture `.aedat` + `_labels.csv` files into `BINNEVT1`,
/// `DVSSBJ1` subject sidecars, and `binning.json` with shared train/test horizon.
pub fn convert_dvs_gesture_dataset(
    raw_dir: &Path,
    out_dir: &Path,
    pool_x: u16,
    pool_y: u16,
    max_train: Option<usize>,
    max_test: Option<usize>,
) -> Result<BinningManifest, String> {
    if !raw_dir.is_dir() {
        return Err(format!(
            "missing DVS128 raw directory {}",
            raw_dir.display()
        ));
    }
    let mut aedat_files: Vec<PathBuf> = fs::read_dir(raw_dir)
        .map_err(|e| format!("read {}: {e}", raw_dir.display()))?
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("aedat"))
        .collect();
    aedat_files.sort();
    if aedat_files.is_empty() {
        return Err(format!("no .aedat files found under {}", raw_dir.display()));
    }

    let mut train_samples = Vec::new();
    let mut train_subjects = Vec::new();
    let mut test_samples = Vec::new();
    let mut test_subjects = Vec::new();

    for aedat_path in &aedat_files {
        let subject_id = parse_subject_id(aedat_path)?;
        let is_train = subject_id as usize <= DVS_GESTURE_TRAIN_SUBJECTS;
        let stem = aedat_path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or("invalid stem")?;
        let csv_path = raw_dir.join(format!("{stem}_labels.csv"));
        if !csv_path.is_file() {
            return Err(format!(
                "missing annotation file {} for {}",
                csv_path.display(),
                aedat_path.display()
            ));
        }

        let raw_bytes =
            fs::read(aedat_path).map_err(|e| format!("read {}: {e}", aedat_path.display()))?;
        let csv_text = fs::read_to_string(&csv_path)
            .map_err(|e| format!("read {}: {e}", csv_path.display()))?;
        let all_events = parse_aedat31_polarity(&raw_bytes)?;
        let spans = parse_labels_csv(&csv_text)?;

        for span in spans {
            let cap_reached = if is_train {
                max_train.is_some_and(|c| train_samples.len() >= c)
            } else {
                max_test.is_some_and(|c| test_samples.len() >= c)
            };
            if cap_reached {
                continue;
            }
            let events: Vec<EventRecord> = all_events
                .iter()
                .filter(|&&(ts, _, _, _)| ts >= span.start_us && ts <= span.end_us)
                .map(|&(ts, x, y, polarity)| {
                    EventRecord::Vision(VisionEvent {
                        time_us: (ts - span.start_us).min(u32::MAX as u64) as u32,
                        x,
                        y,
                        polarity,
                    })
                })
                .collect();
            let sample = EventSample {
                label: span.label,
                events,
            };
            if is_train {
                train_samples.push(sample);
                train_subjects.push(subject_id);
            } else {
                test_samples.push(sample);
                test_subjects.push(subject_id);
            }
        }
    }

    if train_samples.is_empty() || test_samples.is_empty() {
        return Err(format!(
            "DVS128 conversion produced empty split (train={}, test={})",
            train_samples.len(),
            test_samples.len()
        ));
    }

    // Shared-horizon scan across both splits before writing binning.json.
    let train_horizon_s = split_horizon_s(&train_samples);
    let test_horizon_s = split_horizon_s(&test_samples);
    let shared_horizon_s = train_horizon_s.max(test_horizon_s);

    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let train_path = out_dir.join("train.events");
    let test_path = out_dir.join("test.events");

    let train_hdr = EventStreamHeader {
        modality: EventModality::Vision2D,
        width: DVS_GESTURE_WIDTH,
        height: DVS_GESTURE_HEIGHT,
        polarities: DVS_GESTURE_POLARITIES,
        n_classes: DVS_GESTURE_N_CLASSES as u16,
        n_samples: train_samples.len() as u32,
    };
    let test_hdr = EventStreamHeader {
        n_samples: test_samples.len() as u32,
        ..train_hdr
    };

    write_binnevt1(&train_path, train_hdr, &train_samples)?;
    write_binnevt1(&test_path, test_hdr, &test_samples)?;
    write_subject_sidecar(&out_dir.join("train.subjects"), &train_subjects)?;
    write_subject_sidecar(&out_dir.join("test.subjects"), &test_subjects)?;

    let manifest = BinningManifest {
        schema: BINNING_MANIFEST_SCHEMA.into(),
        dataset: "dvs_gesture".into(),
        modality: EventModality::Vision2D,
        sensor_width: DVS_GESTURE_WIDTH,
        sensor_height: DVS_GESTURE_HEIGHT,
        polarities: DVS_GESTURE_POLARITIES,
        n_classes: DVS_GESTURE_N_CLASSES as u16,
        train_horizon_s,
        test_horizon_s,
        shared_horizon_s,
        pool_x,
        pool_y,
        n_train: train_samples.len(),
        n_test: test_samples.len(),
        train_sha256: sha256_file_hex(&train_path)?,
        test_sha256: sha256_file_hex(&test_path)?,
    };
    write_binning_manifest(out_dir, &manifest)?;

    let fixture_marker = out_dir.join("FIXTURE");
    if fixture_marker.is_file() {
        let _ = fs::remove_file(fixture_marker);
    }

    // Verify subject sidecar alignment immediately.
    let read_train_subj = read_subject_sidecar(&out_dir.join("train.subjects"))?;
    let read_test_subj = read_subject_sidecar(&out_dir.join("test.subjects"))?;
    if read_train_subj.len() != train_samples.len() || read_test_subj.len() != test_samples.len() {
        return Err("subject sidecar length mismatch after write".into());
    }

    verify_binning_manifest(out_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_data::load_dvs_gesture_split;

    fn build_aedat31(events: &[(u32, u16, u16, u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"#!AER-DAT3.1\r\n#!END-HEADER\r\n");
        // 28-byte packet header for PolarityEvent (type=1, size=8).
        out.extend_from_slice(&1u16.to_le_bytes()); // eventType
        out.extend_from_slice(&0u16.to_le_bytes()); // eventSource
        out.extend_from_slice(&8u32.to_le_bytes()); // eventSize
        out.extend_from_slice(&4u32.to_le_bytes()); // eventTSOffset
        out.extend_from_slice(&0u32.to_le_bytes()); // eventTSOverflow
        out.extend_from_slice(&(events.len() as u32).to_le_bytes()); // eventCapacity
        out.extend_from_slice(&(events.len() as u32).to_le_bytes()); // eventNumber
        out.extend_from_slice(&(events.len() as u32).to_le_bytes()); // eventValid
        for &(ts, x, y, pol) in events {
            let data = 1u32
                | (((pol as u32) & 1) << 1)
                | (((y as u32) & 0x7fff) << 2)
                | (((x as u32) & 0x7fff) << 17);
            out.extend_from_slice(&data.to_le_bytes());
            out.extend_from_slice(&ts.to_le_bytes());
        }
        out
    }

    #[test]
    fn aedat31_and_labels_csv_roundtrip_with_subject_sidecar() {
        let base = std::env::temp_dir().join(format!("binn_conv_dvs_{}", std::process::id()));
        let raw_dir = base.join("raw");
        let out_dir = base.join("out");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&raw_dir).unwrap();

        // Subject 01 (train) and Subject 24 (test).
        let train_aedat = build_aedat31(&[
            (1_000_000, 10, 20, 1),
            (1_400_000, 12, 22, 0),
            (2_500_000, 50, 60, 1),
        ]);
        let train_csv =
            "class,startTime_usec,endTime_usec\n1,1000000,1500000\n11,2000000,2600000\n";
        fs::write(raw_dir.join("user01_fluorescent.aedat"), train_aedat).unwrap();
        fs::write(raw_dir.join("user01_fluorescent_labels.csv"), train_csv).unwrap();

        let test_aedat = build_aedat31(&[(500_000, 30, 40, 1), (1_300_000, 35, 45, 0)]);
        let test_csv = "class,startTime_usec,endTime_usec\n3,500000,1400000\n";
        fs::write(raw_dir.join("user24_fluorescent.aedat"), test_aedat).unwrap();
        fs::write(raw_dir.join("user24_fluorescent_labels.csv"), test_csv).unwrap();

        let manifest = convert_dvs_gesture_dataset(&raw_dir, &out_dir, 4, 4, None, None).unwrap();
        assert_eq!(manifest.n_train, 2);
        assert_eq!(manifest.n_test, 1);
        assert!((manifest.train_horizon_s - 0.5).abs() < 1e-6);
        assert!((manifest.test_horizon_s - 0.8).abs() < 1e-6);
        assert!((manifest.shared_horizon_s - 0.8).abs() < 1e-6);

        let loaded = load_dvs_gesture_split(&out_dir, None, None).unwrap();
        assert!(!loaded.fixture);
        assert_eq!(loaded.train.len(), 2);
        assert_eq!(loaded.train[0].label, 0);
        assert_eq!(loaded.train[1].label, 10);
        assert_eq!(loaded.test[0].label, 2);
        assert_eq!(loaded.train_subjects.as_deref(), Some(&[1u16, 1][..]));
        assert_eq!(loaded.test_subjects.as_deref(), Some(&[24u16][..]));

        let _ = fs::remove_dir_all(&base);
    }
}
