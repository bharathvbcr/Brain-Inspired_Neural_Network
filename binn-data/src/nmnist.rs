//! Neuromorphic-MNIST (N-MNIST) offline loader — passthrough spike frames.
//!
//! **No external dataset parser runtime dependency.** Raw N-MNIST 5-byte event
//! files are converted offline via `scripts/convert_nmnist.py` into dense
//! `[T × N_IN]` spike bins + labels under `data/nmnist/` (`BINNNMNIST1` cache
//! format). CI uses a deterministic in-memory or on-disk fixture with the same
//! format.
//!
//! Does **not** use [`crate::encoder::LatencyEncoder`] — events are already
//! time-binned spike frames.

use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use binn_core::Rng;

/// Canonical N-MNIST sensor width in pixels.
pub const NMNIST_WIDTH: usize = 34;
/// Canonical N-MNIST sensor height in pixels.
pub const NMNIST_HEIGHT: usize = 34;
/// Canonical N-MNIST polarity channels (ON / OFF).
pub const NMNIST_POLARITIES: usize = 2;
/// Canonical N-MNIST flattened channel count (`2 × 34 × 34 = 2312`).
pub const NMNIST_N_IN: usize = NMNIST_POLARITIES * NMNIST_WIDTH * NMNIST_HEIGHT;
/// Default time bins for offline N-MNIST framing.
pub const NMNIST_DEFAULT_T: usize = 20;
/// Digit classes (`0..10`).
pub const NMNIST_N_CLASSES: usize = 10;
/// Chance accuracy for 10-way classification.
pub const NMNIST_CHANCE: f32 = 1.0 / 10.0;

/// Magic header for the BINN N-MNIST binary cache (`BINNNMNIST1`).
pub const NMNIST_MAGIC: &[u8; 11] = b"BINNNMNIST1";

/// One passthrough N-MNIST example: dense spike frame `[T × N_IN]` row-major + label.
#[derive(Clone, Debug, PartialEq)]
pub struct NmnistSample {
    /// Flat `[t * n_in + c]` spike counts / occupancy in `[0, 1]`.
    pub frames: Vec<f32>,
    pub t: usize,
    pub n_in: usize,
    pub label: u32,
}

impl NmnistSample {
    /// Frame row at time `t` (length `n_in`).
    pub fn frame(&self, t: usize) -> &[f32] {
        let start = t * self.n_in;
        &self.frames[start..start + self.n_in]
    }
}

/// Split of N-MNIST examples.
#[derive(Clone, Debug, PartialEq)]
pub struct NmnistSplit {
    pub train: Vec<NmnistSample>,
    pub test: Vec<NmnistSample>,
    pub n_in: usize,
    pub t: usize,
    pub n_classes: usize,
    /// True when loaded from the CI / smoke fixture (not full N-MNIST).
    pub fixture: bool,
}

/// Resolve cache directory: `$BINN_NMNIST_DIR` or `data/nmnist` relative to CWD.
pub fn default_nmnist_dir() -> PathBuf {
    if let Ok(p) = std::env::var("BINN_NMNIST_DIR") {
        return PathBuf::from(p);
    }
    PathBuf::from("data/nmnist")
}

/// Load a cached N-MNIST split from `dir/{train,test}.bin`.
pub fn load_nmnist_split(dir: &Path) -> Result<NmnistSplit, String> {
    load_nmnist_split_capped(dir, None, None)
}

/// Like [`load_nmnist_split`] with optional per-split decode caps.
pub fn load_nmnist_split_capped(
    dir: &Path,
    max_train: Option<usize>,
    max_test: Option<usize>,
) -> Result<NmnistSplit, String> {
    let train_path = dir.join("train.bin");
    let test_path = dir.join("test.bin");
    if train_path.is_file() && test_path.is_file() {
        warn_if_axis_unverifiable(dir);
        let train = read_bin_capped(&train_path, max_train)?;
        let test = read_bin_capped(&test_path, max_test)?;
        let (n_in, t, n_classes) = dims_from(&train, &test)?;
        return Ok(NmnistSplit {
            train,
            test,
            n_in,
            t,
            n_classes,
            fixture: dir.join("FIXTURE").is_file()
                || dir.file_name().is_some_and(|n| n == "fixture"),
        });
    }
    Err(format!(
        "N-MNIST cache not found under {} (expected train.bin + test.bin). \
         Run `python3 scripts/convert_nmnist.py` for offline conversion; or use the CI fixture.",
        dir.display()
    ))
}

/// Warn when a cache directory lacks `binning.json` proving a shared time axis.
///
/// Mirrors [`crate::shd`] shared-horizon protection: the `BINNNMNIST1` header
/// stores `(n, T, N_IN)`, so `binning.json` is required to verify that train
/// and test splits were binned against a single shared time horizon.
fn warn_if_axis_unverifiable(dir: &Path) {
    if dir.join("binning.json").is_file() {
        return;
    }
    if dir.join("FIXTURE").is_file() || dir.file_name().is_some_and(|n| n == "fixture") {
        return;
    }
    eprintln!(
        "warning: {} has no binning.json, so it cannot be shown that train and \
         test share a time axis. Re-run `scripts/convert_nmnist.py` to settle it.",
        dir.display()
    );
}

/// Load the repo CI N-MNIST fixture, falling back to an in-memory fixture.
pub fn load_nmnist_fixture() -> Result<NmnistSplit, String> {
    let candidates = [
        PathBuf::from("data/nmnist/fixture"),
        PathBuf::from("binn/data/nmnist/fixture"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/nmnist/fixture"),
    ];
    for dir in &candidates {
        if dir.join("train.bin").is_file() && dir.join("test.bin").is_file() {
            let mut split = load_nmnist_split(dir)?;
            split.fixture = true;
            return Ok(split);
        }
    }
    Ok(synthesize_nmnist_fixture(
        32,
        12,
        NMNIST_N_CLASSES,
        100,
        40,
        0xA115_7F18,
    ))
}

/// Write an N-MNIST split to `dir/{train,test}.bin` (+ optional `FIXTURE` marker).
pub fn write_nmnist_split(dir: &Path, split: &NmnistSplit) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    write_bin(&dir.join("train.bin"), &split.train)?;
    write_bin(&dir.join("test.bin"), &split.test)?;
    if split.fixture {
        fs::write(dir.join("FIXTURE"), b"ci-fixture\n").map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Deterministic tiny N-MNIST fixture matching the on-disk format (not scientific N-MNIST).
///
/// Uses `binn_core::Rng` (ChaCha12) and generates balanced per-class visual-like
/// spatiotemporal spike patterns across all `n_classes` digit classes.
pub fn synthesize_nmnist_fixture(
    n_in: usize,
    t: usize,
    n_classes: usize,
    n_train: usize,
    n_test: usize,
    seed: u64,
) -> NmnistSplit {
    assert!(n_in > 0 && t > 0 && n_classes >= 2);
    let mut rng = Rng::new(seed ^ 0x4E4D_4E49_5354);
    let mut mk = |n: usize| -> Vec<NmnistSample> {
        (0..n)
            .map(|idx| {
                let label = (idx % n_classes) as u32;
                let mut frames = vec![0.0f32; t * n_in];
                // Class-conditioned spatial-temporal ON/OFF spike motif + light jitter.
                let base_ch = (label as usize * 3) % n_in;
                let n_spikes = (t / 2).max(2);
                for s in 0..n_spikes {
                    let tt = (s + rng.gen_index(t)) % t;
                    let c = (base_ch + (s % 3) + rng.gen_index(2)) % n_in;
                    frames[tt * n_in + c] = 1.0;
                }
                // Sparse background noise spike.
                let noise_t = rng.gen_index(t);
                let noise_c = rng.gen_index(n_in);
                frames[noise_t * n_in + noise_c] = 1.0;
                NmnistSample {
                    frames,
                    t,
                    n_in,
                    label,
                }
            })
            .collect()
    };
    NmnistSplit {
        train: mk(n_train),
        test: mk(n_test),
        n_in,
        t,
        n_classes,
        fixture: true,
    }
}

/// Compute a pure-Rust SHA-256 hex digest of `data` (zero external crates, GC2).
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Compute a deterministic SHA-256 digest of a dataset cache directory (`train.bin` + `test.bin`),
/// or return an error if files cannot be read.
pub fn cache_dir_sha256(dir: &Path) -> Result<String, String> {
    let mut hasher = Sha256::new();
    for name in ["train.bin", "test.bin"] {
        let p = dir.join(name);
        let bytes = fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        hasher.update(name.as_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    Ok(hasher.finalize_hex())
}

/// Compute a deterministic SHA-256 digest of an in-memory [`NmnistSplit`].
pub fn nmnist_split_sha256(split: &NmnistSplit) -> String {
    let mut hasher = Sha256::new();
    hasher.update(NMNIST_MAGIC);
    hasher.update(&(split.n_in as u64).to_le_bytes());
    hasher.update(&(split.t as u64).to_le_bytes());
    hasher.update(&(split.n_classes as u64).to_le_bytes());
    hasher.update(&[u8::from(split.fixture)]);
    hasher.update(&(split.train.len() as u64).to_le_bytes());
    for s in &split.train {
        hasher.update(&s.label.to_le_bytes());
        for &v in &s.frames {
            hasher.update(&v.to_le_bytes());
        }
    }
    hasher.update(&(split.test.len() as u64).to_le_bytes());
    for s in &split.test {
        hasher.update(&s.label.to_le_bytes());
        for &v in &s.frames {
            hasher.update(&v.to_le_bytes());
        }
    }
    hasher.finalize_hex()
}

/// Incremental pure-Rust FIPS 180-4 SHA-256 hasher (GC2 compliant).
#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    const INIT: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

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

    pub fn new() -> Self {
        Self {
            state: Self::INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
            data = &data[need..];
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            self.update(&pad[..64 - self.buf_len]);
        }
        let zeros = 56 - self.buf_len;
        if zeros > 0 {
            let pad = [0u8; 56];
            self.update(&pad[..zeros]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        let bytes = self.finalize();
        let mut out = String::with_capacity(64);
        for b in bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        let delta = [a, b, c, d, e, f, g, h];
        for (st, dl) in self.state.iter_mut().zip(delta) {
            *st = st.wrapping_add(dl);
        }
    }
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

fn dims_from(
    train: &[NmnistSample],
    test: &[NmnistSample],
) -> Result<(usize, usize, usize), String> {
    let sample = train
        .first()
        .or_else(|| test.first())
        .ok_or_else(|| "empty N-MNIST split".to_string())?;
    let n_in = sample.n_in;
    let t = sample.t;
    let mut max_label = 0u32;
    for s in train.iter().chain(test.iter()) {
        if s.n_in != n_in || s.t != t {
            return Err("inconsistent N-MNIST frame dims".into());
        }
        max_label = max_label.max(s.label);
    }
    Ok((n_in, t, (max_label as usize + 1).max(NMNIST_N_CLASSES)))
}

fn write_bin(path: &Path, samples: &[NmnistSample]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| e.to_string())?;
    f.write_all(NMNIST_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut f, samples.len() as u32)?;
    if let Some(s) = samples.first() {
        write_u32(&mut f, s.t as u32)?;
        write_u32(&mut f, s.n_in as u32)?;
    } else {
        write_u32(&mut f, 0)?;
        write_u32(&mut f, 0)?;
    }
    for s in samples {
        write_u32(&mut f, s.label)?;
        for &v in &s.frames {
            write_f32(&mut f, v)?;
        }
    }
    Ok(())
}

fn read_bin_capped(path: &Path, max_samples: Option<usize>) -> Result<Vec<NmnistSample>, String> {
    let mut f = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
    let mut magic = [0u8; 11];
    f.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != NMNIST_MAGIC {
        return Err(format!("bad N-MNIST magic in {}", path.display()));
    }
    let n_file = read_u32_io(&mut f)?;
    let t = read_u32_io(&mut f)? as usize;
    let n_in = read_u32_io(&mut f)? as usize;
    let n = match max_samples {
        Some(m) if m > 0 => (n_file as usize).min(m),
        _ => n_file as usize,
    };
    let frame_len = t.checked_mul(n_in).ok_or("frame overflow")?;
    let mut out = Vec::with_capacity(n);
    let mut frame_bytes = vec![0u8; frame_len * 4];
    for _ in 0..n {
        let label = read_u32_io(&mut f)?;
        f.read_exact(&mut frame_bytes).map_err(|e| e.to_string())?;
        let mut frames = Vec::with_capacity(frame_len);
        let (words, _remainder) = frame_bytes.as_chunks::<4>();
        for word in words {
            frames.push(f32::from_bits(u32::from_le_bytes(*word)));
        }
        out.push(NmnistSample {
            frames,
            t,
            n_in,
            label,
        });
    }
    Ok(out)
}

fn read_u32_io(f: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn write_u32(f: &mut File, v: u32) -> Result<(), String> {
    f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn write_f32(f: &mut File, v: f32) -> Result<(), String> {
    f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::temp_dir;

    #[test]
    fn roundtrip_nmnist_bin_format() {
        let split = synthesize_nmnist_fixture(16, 8, 10, 20, 10, 42);
        let dir = temp_dir().join(format!("binn_nmnist_rt_{}", std::process::id()));
        write_nmnist_split(&dir, &split).unwrap();
        let loaded = load_nmnist_split(&dir).unwrap();
        assert_eq!(loaded.train.len(), 20);
        assert_eq!(loaded.test.len(), 10);
        assert_eq!(loaded.n_in, 16);
        assert_eq!(loaded.t, 8);
        assert_eq!(loaded.n_classes, 10);
        assert!(loaded.fixture);
        assert_eq!(nmnist_split_sha256(&split), nmnist_split_sha256(&loaded));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_nmnist_fixture_always_works() {
        let split = load_nmnist_fixture().unwrap();
        assert!(split.fixture);
        assert_eq!(split.n_classes, NMNIST_N_CLASSES);
        assert!(!split.train.is_empty());
        assert!(!split.test.is_empty());
    }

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
}
