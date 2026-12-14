//! Offline N-MNIST raw 5-byte binary event → `BINNEVT1` converter.
//!
//! Pure Rust with zero external ML dependencies. Optional archive download
//! helpers are gated behind `--features vision-convert`; `--skip-download`
//! converts locally extracted `Train/<0..9>/*.bin` and `Test/<0..9>/*.bin`
//! directories with no network dependencies.
//!
//! Official split: 60,000 train / 10,000 test across 10 digit classes (`34×34×2`).

use std::fs;
use std::path::{Path, PathBuf};

use binn_data::{
    sha256_file_hex, split_horizon_s, synthesize_nmnist_fixture, verify_binning_manifest,
    write_binnevt1, write_binning_manifest, write_event_split_with_manifest, BinningManifest,
    EventModality, EventRecord, EventSample, EventStreamHeader, VisionEvent,
    BINNING_MANIFEST_SCHEMA, NMNIST_HEIGHT, NMNIST_N_CLASSES, NMNIST_OFFICIAL_TEST_SAMPLES,
    NMNIST_OFFICIAL_TRAIN_SAMPLES, NMNIST_POLARITIES, NMNIST_WIDTH,
};

#[cfg(feature = "vision-convert")]
const NMNIST_MIRROR_HINT: &str = "https://data.mendeley.com/datasets/468j46mzdv/1";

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
    let mut raw_dir = PathBuf::from("data/nmnist/raw");
    let mut out_dir = PathBuf::from("data/nmnist");
    let mut pool_x = 2u16;
    let mut pool_y = 2u16;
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
        "convert-nmnist — N-MNIST raw 5-byte binary events → BINNEVT1 + binning.json\n\n\
         Options:\n\
           --raw-dir DIR       directory containing Train/<0..9>/*.bin and Test/<0..9>/*.bin\n\
           --out-dir DIR       output BINNEVT1 directory (default: data/nmnist)\n\
           --pool-x N          default spatial pool X recorded in binning.json (default: 2)\n\
           --pool-y N          default spatial pool Y recorded in binning.json (default: 2)\n\
           --max-train N       optional train sample cap\n\
           --max-test N        optional test sample cap\n\
           --skip-download     convert local extracted files without network access\n\
           --write-fixture     write deterministic CI smoke fixture to --out-dir\n"
    );
}

fn run(argv: Vec<String>) -> Result<(), String> {
    let args = parse_args(&argv)?;
    if args.write_fixture {
        let split = synthesize_nmnist_fixture(40, 20, 0x4E4D_F187);
        let manifest =
            write_event_split_with_manifest(&args.out_dir, &split, args.pool_x, args.pool_y)?;
        println!(
            "wrote N-MNIST CI fixture to {} ({} train / {} test, shared horizon {:.6}s)",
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

    let manifest = convert_nmnist_dataset(
        &args.raw_dir,
        &args.out_dir,
        args.pool_x,
        args.pool_y,
        args.max_train,
        args.max_test,
    )?;
    println!(
        "OK: wrote N-MNIST BINNEVT1 ({} train / {} test; official={}/{}); shared horizon={:.6}s",
        manifest.n_train,
        manifest.n_test,
        NMNIST_OFFICIAL_TRAIN_SAMPLES,
        NMNIST_OFFICIAL_TEST_SAMPLES,
        manifest.shared_horizon_s
    );
    Ok(())
}

#[cfg(feature = "vision-convert")]
fn maybe_download_archive(args: &Args) -> Result<(), String> {
    if args.raw_dir.join("Train").is_dir() && args.raw_dir.join("Test").is_dir() {
        return Ok(());
    }
    let Some(ref url) = args.download_url else {
        return Err(format!(
            "N-MNIST raw splits not found under {}. Download from {} and extract Train/ + Test/, \
             or pass --download-url <archive.tar.gz> / --skip-download.",
            args.raw_dir.display(),
            NMNIST_MIRROR_HINT
        ));
    };
    fs::create_dir_all(&args.raw_dir).map_err(|e| e.to_string())?;
    let archive_path = args.raw_dir.join("nmnist_download.bin");
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(30))
        .timeout_read(std::time::Duration::from_secs(300))
        .user_agent("binn-nmnist-convert/1.0")
        .build();
    let resp = agent.get(url).call().map_err(|e| e.to_string())?;
    let mut reader = resp.into_reader();
    let mut out = fs::File::create(&archive_path).map_err(|e| e.to_string())?;
    std::io::copy(&mut reader, &mut out).map_err(|e| e.to_string())?;
    Err(format!(
        "downloaded archive to {}; extract Train/ and Test/ into {} and re-run with --skip-download",
        archive_path.display(),
        args.raw_dir.display()
    ))
}

#[cfg(not(feature = "vision-convert"))]
fn maybe_download_archive(args: &Args) -> Result<(), String> {
    if args.raw_dir.join("Train").is_dir() && args.raw_dir.join("Test").is_dir() {
        return Ok(());
    }
    Err(format!(
        "N-MNIST raw splits not found under {} (rebuild with --features vision-convert for \
         download helpers, or extract Train/ + Test/ and pass --skip-download)",
        args.raw_dir.display()
    ))
}

/// Parse one raw N-MNIST 5-byte binary event file.
///
/// Each 40-bit record encodes:
/// - byte 0: `x` in `0..34`
/// - byte 1: `y` in `0..34`
/// - byte 2 bit 7: `polarity` (`0` = OFF, `1` = ON)
/// - byte 2 bits 6..0, byte 3, byte 4: 23-bit big-endian timestamp in microseconds.
pub fn parse_nmnist_bin(bytes: &[u8]) -> Result<Vec<EventRecord>, String> {
    if !bytes.len().is_multiple_of(5) {
        return Err(format!(
            "N-MNIST binary length {} is not a multiple of 5 bytes",
            bytes.len()
        ));
    }
    let mut events = Vec::with_capacity(bytes.len() / 5);
    #[allow(clippy::chunks_exact_to_as_chunks)]
    for chunk in bytes.chunks_exact(5) {
        let x = chunk[0] as u16;
        let y = chunk[1] as u16;
        let polarity = (chunk[2] >> 7) & 1;
        let time_us =
            (((chunk[2] & 0x7f) as u32) << 16) | ((chunk[3] as u32) << 8) | (chunk[4] as u32);
        if x < NMNIST_WIDTH && y < NMNIST_HEIGHT {
            events.push(EventRecord::Vision(VisionEvent {
                time_us,
                x,
                y,
                polarity,
            }));
        }
    }
    Ok(events)
}

fn load_nmnist_raw_split(
    split_dir: &Path,
    max_samples: Option<usize>,
) -> Result<Vec<EventSample>, String> {
    if !split_dir.is_dir() {
        return Err(format!(
            "missing N-MNIST split directory {}",
            split_dir.display()
        ));
    }
    let mut samples = Vec::new();
    for label in 0..NMNIST_N_CLASSES {
        let class_dir = split_dir.join(label.to_string());
        if !class_dir.is_dir() {
            continue;
        }
        let mut files: Vec<PathBuf> = fs::read_dir(&class_dir)
            .map_err(|e| format!("read {}: {e}", class_dir.display()))?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("bin"))
            .collect();
        files.sort();
        for file in files {
            if let Some(cap) = max_samples {
                if samples.len() >= cap {
                    return Ok(samples);
                }
            }
            let raw = fs::read(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
            let events = parse_nmnist_bin(&raw)?;
            samples.push(EventSample {
                label: label as u32,
                events,
            });
        }
    }
    if samples.is_empty() {
        return Err(format!(
            "no .bin samples found under {}",
            split_dir.display()
        ));
    }
    Ok(samples)
}

/// Convert extracted N-MNIST `Train/` and `Test/` splits into `BINNEVT1` + `binning.json`.
///
/// Both splits are scanned before writing `binning.json` so train and test share
/// a single time horizon (`shared_horizon_s = max(train_horizon_s, test_horizon_s)`).
pub fn convert_nmnist_dataset(
    raw_dir: &Path,
    out_dir: &Path,
    pool_x: u16,
    pool_y: u16,
    max_train: Option<usize>,
    max_test: Option<usize>,
) -> Result<BinningManifest, String> {
    let train_samples = load_nmnist_raw_split(&raw_dir.join("Train"), max_train)?;
    let test_samples = load_nmnist_raw_split(&raw_dir.join("Test"), max_test)?;

    // Shared-horizon scan across both splits before emitting any provenance metadata.
    let train_horizon_s = split_horizon_s(&train_samples);
    let test_horizon_s = split_horizon_s(&test_samples);
    let shared_horizon_s = train_horizon_s.max(test_horizon_s);

    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let train_path = out_dir.join("train.events");
    let test_path = out_dir.join("test.events");

    let train_hdr = EventStreamHeader {
        modality: EventModality::Vision2D,
        width: NMNIST_WIDTH,
        height: NMNIST_HEIGHT,
        polarities: NMNIST_POLARITIES,
        n_classes: NMNIST_N_CLASSES as u16,
        n_samples: train_samples.len() as u32,
    };
    let test_hdr = EventStreamHeader {
        n_samples: test_samples.len() as u32,
        ..train_hdr
    };

    write_binnevt1(&train_path, train_hdr, &train_samples)?;
    write_binnevt1(&test_path, test_hdr, &test_samples)?;

    let manifest = BinningManifest {
        schema: BINNING_MANIFEST_SCHEMA.into(),
        dataset: "nmnist".into(),
        modality: EventModality::Vision2D,
        sensor_width: NMNIST_WIDTH,
        sensor_height: NMNIST_HEIGHT,
        polarities: NMNIST_POLARITIES,
        n_classes: NMNIST_N_CLASSES as u16,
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

    verify_binning_manifest(out_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_data::load_nmnist_split;

    fn encode_nmnist_event(x: u8, y: u8, pol: u8, time_us: u32) -> [u8; 5] {
        [
            x,
            y,
            ((pol & 1) << 7) | (((time_us >> 16) & 0x7f) as u8),
            ((time_us >> 8) & 0xff) as u8,
            (time_us & 0xff) as u8,
        ]
    }

    #[test]
    fn nmnist_5byte_parser_decodes_coordinates_polarity_and_timestamp() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&encode_nmnist_event(12, 25, 1, 123_456));
        raw.extend_from_slice(&encode_nmnist_event(33, 0, 0, 299_999));
        let events = parse_nmnist_bin(&raw).unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0],
            EventRecord::Vision(VisionEvent {
                time_us: 123_456,
                x: 12,
                y: 25,
                polarity: 1
            })
        );
        assert_eq!(
            events[1],
            EventRecord::Vision(VisionEvent {
                time_us: 299_999,
                x: 33,
                y: 0,
                polarity: 0
            })
        );
    }

    #[test]
    fn nmnist_converter_roundtrip_shared_horizon_and_provenance() {
        let base = std::env::temp_dir().join(format!("binn_conv_nmnist_{}", std::process::id()));
        let raw_dir = base.join("raw");
        let out_dir = base.join("out");
        let _ = fs::remove_dir_all(&base);

        fs::create_dir_all(raw_dir.join("Train/0")).unwrap();
        fs::create_dir_all(raw_dir.join("Train/1")).unwrap();
        fs::create_dir_all(raw_dir.join("Test/0")).unwrap();
        fs::create_dir_all(raw_dir.join("Test/1")).unwrap();

        fs::write(
            raw_dir.join("Train/0/00001.bin"),
            encode_nmnist_event(5, 6, 1, 150_000),
        )
        .unwrap();
        fs::write(
            raw_dir.join("Train/1/00002.bin"),
            encode_nmnist_event(20, 21, 0, 200_000),
        )
        .unwrap();
        fs::write(
            raw_dir.join("Test/0/00001.bin"),
            encode_nmnist_event(7, 8, 1, 290_000),
        )
        .unwrap();
        fs::write(
            raw_dir.join("Test/1/00002.bin"),
            encode_nmnist_event(22, 23, 0, 180_000),
        )
        .unwrap();

        let manifest = convert_nmnist_dataset(&raw_dir, &out_dir, 2, 2, None, None).unwrap();
        assert_eq!(manifest.n_train, 2);
        assert_eq!(manifest.n_test, 2);
        assert!((manifest.train_horizon_s - 0.20).abs() < 1e-6);
        assert!((manifest.test_horizon_s - 0.29).abs() < 1e-6);
        assert!((manifest.shared_horizon_s - 0.29).abs() < 1e-6);

        let loaded = load_nmnist_split(&out_dir, None, None).unwrap();
        assert!(!loaded.fixture);
        assert_eq!(loaded.train.len(), 2);
        assert_eq!(loaded.test.len(), 2);
        assert_eq!(loaded.train[0].label, 0);
        assert_eq!(loaded.train[1].label, 1);

        let _ = fs::remove_dir_all(&base);
    }
}
