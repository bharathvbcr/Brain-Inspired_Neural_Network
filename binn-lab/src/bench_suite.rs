//! Cross-simulator benchmark fixture generator, binary exporter, and BINN runner.
//!
//! Engineering performance benchmark harness only — isolated from frozen
//! scientific protocols (C1, C2, C3, R1, R2, SHD) and their config hashes.
//! Modeled work counters are software work proxies, **not hardware energy**.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use binn_core::{Csr, Rng, Tick};
use binn_engine::{
    Cell, Engine, EngineWorkCounters, PartitionPlan, SpikeLog, DELTA_THETA, K, TAU_THETA,
    THETA_REST,
};

/// Magic bytes for exported binary CSR + stimulus fixtures (`BINNFIX1`).
pub const FIXTURE_MAGIC: &[u8; 8] = b"BINNFIX1";
/// Current fixture binary format version.
pub const FIXTURE_VERSION: u32 = 1;
/// Exact byte size of the little-endian fixture header.
pub const FIXTURE_HEADER_BYTES: usize = 72;

/// Magic bytes for exported binary spike rasters (`BINNSPK1`).
pub const SPIKE_RASTER_MAGIC: &[u8; 8] = b"BINNSPK1";

/// Graph topology family for benchmark fixtures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyKind {
    ErdosRenyi = 0,
    Modular = 1,
}

impl TopologyKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TopologyKind::ErdosRenyi => "er",
            TopologyKind::Modular => "modular",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "er" | "erdos-renyi" | "erdos_renyi" => Ok(TopologyKind::ErdosRenyi),
            "modular" | "mod" => Ok(TopologyKind::Modular),
            _ => Err(format!(
                "unknown topology '{s}' (expected 'er' or 'modular')"
            )),
        }
    }

    fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(TopologyKind::ErdosRenyi),
            1 => Ok(TopologyKind::Modular),
            _ => Err(format!("invalid topology tag {v}")),
        }
    }
}

/// Neuron model track for cross-simulator comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackKind {
    /// Canonical single-compartment LIF (`tau_eff = 10.0`, conceptual `g_c = 0`).
    ///
    /// In BINN's multi-compartment `Cell`, `Cell::deposit` couples impulses to
    /// the soma via `v += g_c * amount`, so setting `g_c = 0` directly would
    /// decouple the soma from synaptic deposits. Instead, BINN sets `g_c = 1.0`,
    /// `tau_m = 50.0` (`tau_eff = tau_m / (1 + K * g_c) = 10.0`), and
    /// `tau_d = 1e-5` (instantaneous dendritic collapse between ticks), which
    /// recovers the exact single-compartment somatic LIF ODE to f32 precision
    /// without altering `binn-engine::Cell`.
    SingleLif = 0,
    /// Multi-compartment dendritic LIF (`K = 4`, `g_c = 1.0`, adaptive `theta`).
    DendriticLif = 1,
}

impl TrackKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TrackKind::SingleLif => "single_lif",
            TrackKind::DendriticLif => "dendritic_lif",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "single_lif" | "single-lif" | "single" | "lif" => Ok(TrackKind::SingleLif),
            "dendritic_lif" | "dendritic-lif" | "dendritic" | "multi" => {
                Ok(TrackKind::DendriticLif)
            }
            _ => Err(format!(
                "unknown track '{s}' (expected 'single_lif' or 'dendritic_lif')"
            )),
        }
    }

    fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(TrackKind::SingleLif),
            1 => Ok(TrackKind::DendriticLif),
            _ => Err(format!("invalid track tag {v}")),
        }
    }

    /// Returns `(tau_m, tau_d, g_c, effective_tau_m)` for BINN's `Cell`.
    pub fn cell_params(self) -> (f32, f32, f32, f32) {
        match self {
            TrackKind::SingleLif => (50.0, 1e-5, 1.0, 10.0),
            TrackKind::DendriticLif => (10.0, 10.0, 1.0, 10.0),
        }
    }
}

/// Named synapse-count preset for scaling benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalePreset {
    pub name: &'static str,
    pub n_cells: usize,
    pub fan_out: usize,
}

impl ScalePreset {
    pub const S100K: Self = Self {
        name: "100k",
        n_cells: 2_000,
        fan_out: 50,
    };
    pub const S1M: Self = Self {
        name: "1m",
        n_cells: 10_000,
        fan_out: 100,
    };
    pub const S10M: Self = Self {
        name: "10m",
        n_cells: 50_000,
        fan_out: 200,
    };

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "100k" | "1e5" | "100000" => Ok(Self::S100K),
            "1m" | "1e6" | "1000000" => Ok(Self::S1M),
            "10m" | "1e7" | "10000000" => Ok(Self::S10M),
            _ => Err(format!(
                "unknown scale '{s}' (expected '100k', '1m', or '10m')"
            )),
        }
    }
}

/// Specification for deterministically generating a benchmark fixture.
#[derive(Clone, Debug)]
pub struct FixtureSpec {
    pub topology: TopologyKind,
    pub track: TrackKind,
    pub n_cells: usize,
    pub fan_out: usize,
    pub ticks: u32,
    pub max_delay: u32,
    pub seed: u64,
    pub n_modules: usize,
    pub intra_module_prob: f64,
}

impl FixtureSpec {
    pub fn from_preset(
        preset: ScalePreset,
        topology: TopologyKind,
        track: TrackKind,
        seed: u64,
        ticks: u32,
        max_delay: u32,
    ) -> Self {
        Self {
            topology,
            track,
            n_cells: preset.n_cells,
            fan_out: preset.fan_out,
            ticks,
            max_delay: max_delay.max(1),
            seed,
            n_modules: 8,
            intra_module_prob: 0.80,
        }
    }
}

/// Complete, self-contained CSR graph + cell parameters + external spike schedule.
#[derive(Clone, Debug)]
pub struct BenchFixture {
    pub topology: TopologyKind,
    pub track: TrackKind,
    pub n_cells: u32,
    pub ticks: u32,
    pub max_delay: u32,
    pub seed: u64,
    pub tau_m: f32,
    pub tau_d: f32,
    pub g_c: f32,
    pub theta_rest: f32,
    pub tau_theta: f32,
    pub delta_theta: f32,
    pub row_ptr: Vec<u32>,
    pub col: Vec<u32>,
    pub weights: Vec<f32>,
    pub delays: Vec<u32>,
    pub event_ticks: Vec<u32>,
    pub event_cells: Vec<u32>,
    pub event_branches: Vec<u32>,
    pub event_amounts: Vec<f32>,
}

impl BenchFixture {
    /// Generate a deterministic connected CSR fixture from `spec`.
    pub fn generate(spec: &FixtureSpec) -> Self {
        assert!(spec.n_cells >= 2, "n_cells must be >= 2");
        assert!(
            spec.fan_out > 0 && spec.fan_out < spec.n_cells,
            "fan_out must be in 1..n_cells (got {} for n_cells={})",
            spec.fan_out,
            spec.n_cells
        );
        assert!(spec.ticks >= 1, "ticks must be >= 1");
        assert!(spec.max_delay >= 1, "max_delay must be >= 1");

        let n = spec.n_cells;
        let fan_out = spec.fan_out;
        let nnz = n
            .checked_mul(fan_out)
            .expect("synapse count overflowed usize");
        assert!(
            u32::try_from(nnz).is_ok(),
            "synapse count {nnz} exceeds u32::MAX"
        );

        let mut rng = Rng::new(spec.seed ^ 0xB177_F170_5EED_0001);
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col = Vec::with_capacity(nnz);
        let mut weights = Vec::with_capacity(nnz);
        let mut delays = Vec::with_capacity(nnz);
        let mut seen_stamp = vec![0u32; n];
        let mut row_targets = Vec::with_capacity(fan_out);

        let n_mods = spec.n_modules.max(2).min(n);
        let mod_size = (n / n_mods).max(1);
        let w_scale = 0.28f32 / (fan_out as f32).sqrt();

        row_ptr.push(0u32);
        for pre in 0..n {
            let stamp = (pre as u32) + 1;
            seen_stamp[pre] = stamp; // exclude self-loops
            row_targets.clear();

            let pre_mod = (pre / mod_size).min(n_mods - 1);
            let mod_start = pre_mod * mod_size;
            let mod_end = if pre_mod + 1 == n_mods {
                n
            } else {
                (mod_start + mod_size).min(n)
            };
            let mod_len = mod_end - mod_start;

            while row_targets.len() < fan_out {
                let target = match spec.topology {
                    TopologyKind::ErdosRenyi => rng.gen_index(n),
                    TopologyKind::Modular => {
                        let pick_intra =
                            mod_len > fan_out && rng.next_f64() < spec.intra_module_prob;
                        if pick_intra {
                            mod_start + rng.gen_index(mod_len)
                        } else {
                            rng.gen_index(n)
                        }
                    }
                };
                if seen_stamp[target] != stamp {
                    seen_stamp[target] = stamp;
                    row_targets.push(target as u32);
                }
            }
            row_targets.sort_unstable();

            // 80% excitatory, 20% inhibitory neurons by presynaptic index
            // (Dale-like sign structure keeps recurrent cascades active yet bounded).
            let is_inhib = pre % 5 == 4;
            for &post in &row_targets {
                col.push(post);
                let jitter = 0.8 + 0.4 * rng.next_f32();
                let w = if is_inhib {
                    -1.4 * w_scale * jitter
                } else {
                    w_scale * jitter
                };
                weights.push(w);
                let d = 1u32 + (rng.next_u64() % u64::from(spec.max_delay)) as u32;
                delays.push(d);
            }
            row_ptr.push(col.len() as u32);
        }

        // Sparse external spike schedule: drive ~1.5% of cells per tick
        // (minimum 4 cells/tick) across ticks 1..=spec.ticks.
        let driven_per_tick = ((n * 3) / 200).clamp(4, n.min(256));
        let n_events = (spec.ticks as usize) * driven_per_tick;
        let mut event_ticks = Vec::with_capacity(n_events);
        let mut event_cells = Vec::with_capacity(n_events);
        let mut event_branches = Vec::with_capacity(n_events);
        let mut event_amounts = Vec::with_capacity(n_events);

        let mut tick_cells = Vec::with_capacity(driven_per_tick);
        let mut ev_stamp = vec![0u32; n];
        for tick in 1..=spec.ticks {
            tick_cells.clear();
            while tick_cells.len() < driven_per_tick {
                let c = rng.gen_index(n);
                if ev_stamp[c] != tick {
                    ev_stamp[c] = tick;
                    tick_cells.push(c as u32);
                }
            }
            tick_cells.sort_unstable();
            for (idx, &cell) in tick_cells.iter().enumerate() {
                event_ticks.push(tick);
                event_cells.push(cell);
                let branch = match spec.track {
                    TrackKind::SingleLif => 0u32,
                    TrackKind::DendriticLif => (idx % K) as u32,
                };
                event_branches.push(branch);
                // Impulse slightly above THETA_REST (1.0) guarantees immediate
                // external-driven spikes that cascade through recurrent CSR edges.
                event_amounts.push(1.15f32);
            }
        }

        let (tau_m, tau_d, g_c, _) = spec.track.cell_params();
        Self {
            topology: spec.topology,
            track: spec.track,
            n_cells: n as u32,
            ticks: spec.ticks,
            max_delay: spec.max_delay,
            seed: spec.seed,
            tau_m,
            tau_d,
            g_c,
            theta_rest: THETA_REST,
            tau_theta: TAU_THETA,
            delta_theta: DELTA_THETA,
            row_ptr,
            col,
            weights,
            delays,
            event_ticks,
            event_cells,
            event_branches,
            event_amounts,
        }
    }

    pub fn nnz(&self) -> usize {
        self.col.len()
    }

    pub fn n_events(&self) -> usize {
        self.event_ticks.len()
    }

    /// Encode this fixture into the canonical `BINNFIX1` binary representation
    /// and write it to `bin_path`, plus companion `<stem>.meta.json` if `meta_path`
    /// is provided. Returns the SHA-256 hex digest of the `.bin` file.
    pub fn write_binary(
        &self,
        bin_path: &Path,
        meta_path: Option<&Path>,
    ) -> Result<String, String> {
        if let Some(parent) = bin_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
        let mut hasher = Sha256::new();
        {
            let file = File::create(bin_path).map_err(|e| format!("create bin failed: {e}"))?;
            let mut w = BufWriter::new(file);

            let mut write_hashed = |bytes: &[u8]| -> Result<(), String> {
                hasher.update(bytes);
                w.write_all(bytes).map_err(|e| format!("write failed: {e}"))
            };

            let mut header = [0u8; FIXTURE_HEADER_BYTES];
            header[0..8].copy_from_slice(FIXTURE_MAGIC);
            header[8..12].copy_from_slice(&FIXTURE_VERSION.to_le_bytes());
            header[12..16].copy_from_slice(&(self.topology as u32).to_le_bytes());
            header[16..20].copy_from_slice(&(self.track as u32).to_le_bytes());
            header[20..24].copy_from_slice(&self.n_cells.to_le_bytes());
            header[24..28].copy_from_slice(&(self.nnz() as u32).to_le_bytes());
            header[28..32].copy_from_slice(&(self.n_events() as u32).to_le_bytes());
            header[32..36].copy_from_slice(&self.ticks.to_le_bytes());
            header[36..40].copy_from_slice(&self.max_delay.to_le_bytes());
            header[40..48].copy_from_slice(&self.seed.to_le_bytes());
            header[48..52].copy_from_slice(&self.tau_m.to_le_bytes());
            header[52..56].copy_from_slice(&self.tau_d.to_le_bytes());
            header[56..60].copy_from_slice(&self.g_c.to_le_bytes());
            header[60..64].copy_from_slice(&self.theta_rest.to_le_bytes());
            header[64..68].copy_from_slice(&self.tau_theta.to_le_bytes());
            header[68..72].copy_from_slice(&self.delta_theta.to_le_bytes());
            write_hashed(&header)?;

            write_u32_slice(&mut write_hashed, &self.row_ptr)?;
            write_u32_slice(&mut write_hashed, &self.col)?;
            write_f32_slice(&mut write_hashed, &self.weights)?;
            write_u32_slice(&mut write_hashed, &self.delays)?;
            write_u32_slice(&mut write_hashed, &self.event_ticks)?;
            write_u32_slice(&mut write_hashed, &self.event_cells)?;
            write_u32_slice(&mut write_hashed, &self.event_branches)?;
            write_f32_slice(&mut write_hashed, &self.event_amounts)?;
            w.flush().map_err(|e| format!("flush failed: {e}"))?;
        }
        let digest = hasher.finalize_hex();

        if let Some(mp) = meta_path {
            if let Some(parent) = mp.parent() {
                fs::create_dir_all(parent).map_err(|e| format!("create meta dir failed: {e}"))?;
            }
            let (_, _, _, effective_tau_m) = self.track.cell_params();
            let conceptual_g_c = match self.track {
                TrackKind::SingleLif => 0.0f32,
                TrackKind::DendriticLif => self.g_c,
            };
            let meta_json = format!(
                "{{\n  \"format\": \"BINNFIX1\",\n  \"version\": {},\n  \"fixture_sha256\": \"{}\",\n  \"bin_file\": \"{}\",\n  \"topology\": \"{}\",\n  \"track\": \"{}\",\n  \"n_cells\": {},\n  \"nnz\": {},\n  \"n_events\": {},\n  \"ticks\": {},\n  \"max_delay\": {},\n  \"seed\": {},\n  \"cell_params\": {{\n    \"tau_m\": {},\n    \"tau_d\": {},\n    \"g_c\": {},\n    \"effective_tau_m\": {},\n    \"conceptual_g_c\": {},\n    \"theta_rest\": {},\n    \"tau_theta\": {},\n    \"delta_theta\": {},\n    \"compartments_k\": {}\n  }}\n}}\n",
                FIXTURE_VERSION,
                digest,
                bin_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("fixture.bin"),
                self.topology.as_str(),
                self.track.as_str(),
                self.n_cells,
                self.nnz(),
                self.n_events(),
                self.ticks,
                self.max_delay,
                self.seed,
                self.tau_m,
                self.tau_d,
                self.g_c,
                effective_tau_m,
                conceptual_g_c,
                self.theta_rest,
                self.tau_theta,
                self.delta_theta,
                K,
            );
            fs::write(mp, meta_json).map_err(|e| format!("write meta failed: {e}"))?;
        }

        Ok(digest)
    }

    /// Load a `BINNFIX1` fixture from `bin_path` and return `(fixture, sha256_hex)`.
    pub fn read_binary(bin_path: &Path) -> Result<(Self, String), String> {
        let file = File::open(bin_path).map_err(|e| format!("open bin failed: {e}"))?;
        let mut r = BufReader::new(file);
        let mut hasher = Sha256::new();

        let mut read_exact_hashed = |buf: &mut [u8]| -> Result<(), String> {
            r.read_exact(buf).map_err(|e| format!("read failed: {e}"))?;
            hasher.update(buf);
            Ok(())
        };

        let mut header = [0u8; FIXTURE_HEADER_BYTES];
        read_exact_hashed(&mut header)?;
        if &header[0..8] != FIXTURE_MAGIC {
            return Err("invalid fixture magic (expected BINNFIX1)".into());
        }
        let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
        if version != FIXTURE_VERSION {
            return Err(format!("unsupported fixture version {version}"));
        }
        let topology =
            TopologyKind::from_u32(u32::from_le_bytes(header[12..16].try_into().unwrap()))?;
        let track = TrackKind::from_u32(u32::from_le_bytes(header[16..20].try_into().unwrap()))?;
        let n_cells = u32::from_le_bytes(header[20..24].try_into().unwrap());
        let nnz = u32::from_le_bytes(header[24..28].try_into().unwrap()) as usize;
        let n_events = u32::from_le_bytes(header[28..32].try_into().unwrap()) as usize;
        let ticks = u32::from_le_bytes(header[32..36].try_into().unwrap());
        let max_delay = u32::from_le_bytes(header[36..40].try_into().unwrap());
        let seed = u64::from_le_bytes(header[40..48].try_into().unwrap());
        let tau_m = f32::from_le_bytes(header[48..52].try_into().unwrap());
        let tau_d = f32::from_le_bytes(header[52..56].try_into().unwrap());
        let g_c = f32::from_le_bytes(header[56..60].try_into().unwrap());
        let theta_rest = f32::from_le_bytes(header[60..64].try_into().unwrap());
        let tau_theta = f32::from_le_bytes(header[64..68].try_into().unwrap());
        let delta_theta = f32::from_le_bytes(header[68..72].try_into().unwrap());

        let row_ptr = read_u32_vec(&mut read_exact_hashed, (n_cells as usize) + 1)?;
        let col = read_u32_vec(&mut read_exact_hashed, nnz)?;
        let weights = read_f32_vec(&mut read_exact_hashed, nnz)?;
        let delays = read_u32_vec(&mut read_exact_hashed, nnz)?;
        let event_ticks = read_u32_vec(&mut read_exact_hashed, n_events)?;
        let event_cells = read_u32_vec(&mut read_exact_hashed, n_events)?;
        let event_branches = read_u32_vec(&mut read_exact_hashed, n_events)?;
        let event_amounts = read_f32_vec(&mut read_exact_hashed, n_events)?;

        if delays.contains(&0) {
            return Err("fixture contains zero synaptic delay (invariant delay >= 1)".into());
        }

        let digest = hasher.finalize_hex();
        Ok((
            Self {
                topology,
                track,
                n_cells,
                ticks,
                max_delay,
                seed,
                tau_m,
                tau_d,
                g_c,
                theta_rest,
                tau_theta,
                delta_theta,
                row_ptr,
                col,
                weights,
                delays,
                event_ticks,
                event_cells,
                event_branches,
                event_amounts,
            },
            digest,
        ))
    }

    /// Construct a fresh BINN `Engine` configured with this fixture's cells,
    /// connectivity, weights, and positive integer delays (without queueing events).
    pub fn build_engine(&self) -> Engine {
        let n = self.n_cells as usize;
        let mut engine = Engine::new();
        for _ in 0..n {
            let mut cell = Cell::new(self.tau_m);
            cell.tau_d = self.tau_d;
            cell.g_c = self.g_c;
            cell.theta = self.theta_rest;
            engine.push_cell(cell);
        }
        let csr = Csr::from_parts_with_ncols(self.row_ptr.clone(), self.col.clone(), n)
            .expect("valid benchmark CSR");
        engine.set_connectivity(csr, self.weights.clone());

        let all_unit_delay = self.delays.iter().all(|&d| d == 1);
        if !all_unit_delay {
            let syns = engine.syn.as_mut_slice();
            for (syn, &d) in syns.iter_mut().zip(&self.delays) {
                assert!(d >= 1, "synapse delay must be >= 1");
                syn.delay = Tick::from(d);
            }
        }
        engine
    }

    /// Queue all external stimulus impulses from this fixture onto `engine`.
    pub fn enqueue_stimulus(&self, engine: &mut Engine) {
        for i in 0..self.n_events() {
            engine.inject_weighted(
                self.event_cells[i],
                self.event_branches[i] as u8,
                Tick::from(self.event_ticks[i]),
                self.event_amounts[i],
            );
        }
    }
}

/// Robust spread statistics (median, IQR, MAD) over repeated benchmark samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpreadStats {
    pub count: usize,
    pub median: f64,
    pub q25: f64,
    pub q75: f64,
    pub iqr: f64,
    pub mad: f64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
}

impl SpreadStats {
    pub fn from_samples(samples: &[f64]) -> Self {
        assert!(
            !samples.is_empty(),
            "SpreadStats requires at least 1 sample"
        );
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let count = sorted.len();
        let median = quantile_sorted(&sorted, 0.50);
        let q25 = quantile_sorted(&sorted, 0.25);
        let q75 = quantile_sorted(&sorted, 0.75);
        let iqr = q75 - q25;
        let mut abs_devs: Vec<f64> = sorted.iter().map(|&x| (x - median).abs()).collect();
        abs_devs.sort_by(|a, b| a.total_cmp(b));
        let mad = quantile_sorted(&abs_devs, 0.50);
        let mean = sorted.iter().sum::<f64>() / count as f64;
        Self {
            count,
            median,
            q25,
            q75,
            iqr,
            mad,
            min: sorted[0],
            max: sorted[count - 1],
            mean,
        }
    }
}

fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = p * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Outcome of a single timed BINN benchmark run.
#[derive(Clone, Debug)]
pub struct BinnRunMetrics {
    pub mode: &'static str,
    pub wall_secs: f64,
    pub synaptic_deliveries_per_sec: f64,
    pub peak_rss_bytes: u64,
    pub work: EngineWorkCounters,
    pub spike_count: usize,
    pub spike_raster_sha256: String,
    pub cut_edges: usize,
}

/// Run both BINN sequential (`step_until`) and partitioned (`step_until_partitioned`)
/// on `fixture` with explicit warmup iterations, returning both metrics and
/// verifying exact bit-for-bit spike and work-counter equality.
pub fn run_binn_both_modes(
    fixture: &BenchFixture,
    warmup: usize,
    n_partitions: usize,
    dump_spikes_path: Option<&Path>,
) -> Result<(BinnRunMetrics, BinnRunMetrics), String> {
    let mut seq_engine = fixture.build_engine();
    let plan = PartitionPlan::degree_balanced(&seq_engine.conn, n_partitions.max(2));
    let cut_edges = plan.cut_edges();
    let until = Tick::from(fixture.ticks);

    // Warmup sequential
    for _ in 0..warmup {
        seq_engine.reset_state();
        seq_engine.reset_work();
        fixture.enqueue_stimulus(&mut seq_engine);
        let _ = seq_engine.step_until(until);
    }

    // Timed sequential
    seq_engine.reset_state();
    seq_engine.reset_work();
    fixture.enqueue_stimulus(&mut seq_engine);
    let rss_seq_before = peak_rss_bytes();
    let t0 = Instant::now();
    let seq_spikes = seq_engine.step_until(until);
    let seq_wall = t0.elapsed().as_secs_f64();
    let seq_rss = peak_rss_bytes().max(rss_seq_before);
    let seq_work = seq_engine.work();
    let seq_hash = hash_spike_log(&seq_spikes);

    if let Some(path) = dump_spikes_path {
        write_spike_raster(path, &seq_spikes)?;
    }

    // Free sequential engine before building partitioned to keep peak RSS accurate
    // at 10M synapses.
    drop(seq_engine);

    let mut par_engine = fixture.build_engine();
    for _ in 0..warmup {
        par_engine.reset_state();
        par_engine.reset_work();
        fixture.enqueue_stimulus(&mut par_engine);
        let _ = par_engine.step_until_partitioned(until, &plan);
    }

    par_engine.reset_state();
    par_engine.reset_work();
    fixture.enqueue_stimulus(&mut par_engine);
    let rss_par_before = peak_rss_bytes();
    let t1 = Instant::now();
    let par_spikes = par_engine.step_until_partitioned(until, &plan);
    let par_wall = t1.elapsed().as_secs_f64();
    let par_rss = peak_rss_bytes().max(rss_par_before);
    let par_work = par_engine.work();
    let par_hash = hash_spike_log(&par_spikes);

    if seq_spikes != par_spikes {
        return Err(format!(
            "PARITY FAIL: BINN sequential ({} spikes, sha256={seq_hash}) != partitioned ({} spikes, sha256={par_hash})",
            seq_spikes.len(),
            par_spikes.len(),
        ));
    }
    if seq_work != par_work {
        return Err(format!(
            "PARITY FAIL: BINN sequential work {seq_work:?} != partitioned work {par_work:?}"
        ));
    }

    let seq_dps = if seq_wall > 0.0 {
        (seq_work.synaptic_deliveries as f64) / seq_wall
    } else {
        0.0
    };
    let par_dps = if par_wall > 0.0 {
        (par_work.synaptic_deliveries as f64) / par_wall
    } else {
        0.0
    };

    Ok((
        BinnRunMetrics {
            mode: "binn_seq",
            wall_secs: seq_wall,
            synaptic_deliveries_per_sec: seq_dps,
            peak_rss_bytes: seq_rss,
            work: seq_work,
            spike_count: seq_spikes.len(),
            spike_raster_sha256: seq_hash,
            cut_edges,
        },
        BinnRunMetrics {
            mode: "binn_part",
            wall_secs: par_wall,
            synaptic_deliveries_per_sec: par_dps,
            peak_rss_bytes: par_rss,
            work: par_work,
            spike_count: par_spikes.len(),
            spike_raster_sha256: par_hash,
            cut_edges,
        },
    ))
}

/// Hash a `SpikeLog` deterministically with SHA-256 over exact `(tick, cell)` pairs.
pub fn hash_spike_log(log: &SpikeLog) -> String {
    let mut h = Sha256::new();
    h.update(&(log.len() as u64).to_le_bytes());
    for sp in log.as_slice() {
        h.update(&sp.t.to_le_bytes());
        h.update(&sp.cell.to_le_bytes());
    }
    h.finalize_hex()
}

/// Write a `SpikeLog` to the compact `BINNSPK1` binary format for Python parity checks.
pub fn write_spike_raster(path: &Path, log: &SpikeLog) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create spike dir failed: {e}"))?;
    }
    let file = File::create(path).map_err(|e| format!("create spike raster failed: {e}"))?;
    let mut w = BufWriter::new(file);
    w.write_all(SPIKE_RASTER_MAGIC)
        .map_err(|e| format!("write magic failed: {e}"))?;
    w.write_all(&(log.len() as u64).to_le_bytes())
        .map_err(|e| format!("write count failed: {e}"))?;
    for sp in log.as_slice() {
        w.write_all(&sp.t.to_le_bytes())
            .map_err(|e| format!("write tick failed: {e}"))?;
    }
    for sp in log.as_slice() {
        w.write_all(&sp.cell.to_le_bytes())
            .map_err(|e| format!("write cell failed: {e}"))?;
    }
    w.flush()
        .map_err(|e| format!("flush spike raster failed: {e}"))
}

/// Best-effort peak resident set size in bytes (safe, zero-unsafe).
pub fn peak_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    let kb: u64 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                    return kb.saturating_mul(1024);
                }
            }
        }
        0
    }
    #[cfg(target_os = "macos")]
    {
        use std::process::Command;
        let pid = std::process::id().to_string();
        if let Ok(out) = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output() {
            if let Ok(s) = String::from_utf8(out.stdout) {
                let kb: u64 = s.trim().parse().unwrap_or(0);
                return kb.saturating_mul(1024);
            }
        }
        0
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

fn write_u32_slice(
    write_fn: &mut impl FnMut(&[u8]) -> Result<(), String>,
    data: &[u32],
) -> Result<(), String> {
    let mut buf = Vec::with_capacity(4096 * 4);
    for chunk in data.chunks(4096) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        write_fn(&buf)?;
    }
    Ok(())
}

fn write_f32_slice(
    write_fn: &mut impl FnMut(&[u8]) -> Result<(), String>,
    data: &[f32],
) -> Result<(), String> {
    let mut buf = Vec::with_capacity(4096 * 4);
    for chunk in data.chunks(4096) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        write_fn(&buf)?;
    }
    Ok(())
}

fn read_u32_vec(
    read_fn: &mut impl FnMut(&mut [u8]) -> Result<(), String>,
    len: usize,
) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(len);
    let mut buf = vec![0u8; 4096 * 4];
    let mut remaining = len;
    while remaining > 0 {
        let take = remaining.min(4096);
        let slice = &mut buf[..take * 4];
        read_fn(slice)?;
        for &bytes in slice.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(bytes));
        }
        remaining -= take;
    }
    Ok(out)
}

fn read_f32_vec(
    read_fn: &mut impl FnMut(&mut [u8]) -> Result<(), String>,
    len: usize,
) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(len);
    let mut buf = vec![0u8; 4096 * 4];
    let mut remaining = len;
    while remaining > 0 {
        let take = remaining.min(4096);
        let slice = &mut buf[..take * 4];
        read_fn(slice)?;
        for &bytes in slice.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(bytes));
        }
        remaining -= take;
    }
    Ok(out)
}

/// Pure safe Rust FIPS 180-4 SHA-256 hasher (zero external crate dependencies).
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    pub fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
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
            let block: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        let digest = self.finalize();
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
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
        for (&k_i, &w_i) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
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
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn sha256_matches_fips_180_4_vectors() {
        let mut h_empty = Sha256::new();
        h_empty.update(b"");
        assert_eq!(
            h_empty.finalize_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut h_abc = Sha256::new();
        h_abc.update(b"abc");
        assert_eq!(
            h_abc.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn single_lif_cell_params_match_pure_leak_ode() {
        let (tau_m, tau_d, g_c, tau_eff) = TrackKind::SingleLif.cell_params();
        let mut cell = Cell::new(tau_m);
        cell.tau_d = tau_d;
        cell.g_c = g_c;
        assert!(!cell.deposit(0, 0.5));
        assert!((cell.v - 0.5).abs() < 1e-6);
        cell.advance_to(1);
        let expected = 0.5f32 * (-1.0f32 / tau_eff).exp();
        assert!(
            (cell.v - expected).abs() < 1e-5,
            "got {}, expected {}",
            cell.v,
            expected
        );
    }

    #[test]
    fn fixture_binary_roundtrip_and_binn_parity() {
        let spec = FixtureSpec {
            topology: TopologyKind::Modular,
            track: TrackKind::SingleLif,
            n_cells: 256,
            fan_out: 32,
            ticks: 20,
            max_delay: 4,
            seed: 42,
            n_modules: 8,
            intra_module_prob: 0.8,
        };
        let fixture = BenchFixture::generate(&spec);
        assert_eq!(fixture.nnz(), 256 * 32);
        assert!(fixture.delays.iter().all(|&d| (1..=4).contains(&d)));

        let tmp = env::temp_dir().join("binn_bench_suite_roundtrip_test.bin");
        let meta = env::temp_dir().join("binn_bench_suite_roundtrip_test.meta.json");
        let sha_written = fixture.write_binary(&tmp, Some(&meta)).expect("write");
        let (loaded, sha_read) = BenchFixture::read_binary(&tmp).expect("read");
        assert_eq!(sha_written, sha_read);
        assert_eq!(loaded.row_ptr, fixture.row_ptr);
        assert_eq!(loaded.col, fixture.col);
        assert_eq!(loaded.weights, fixture.weights);
        assert_eq!(loaded.delays, fixture.delays);
        assert_eq!(loaded.event_ticks, fixture.event_ticks);

        let (seq, par) = run_binn_both_modes(&loaded, 1, 4, None).expect("parity");
        assert!(seq.spike_count > 0);
        assert!(seq.work.synaptic_deliveries > 0);
        assert!(seq.cut_edges > 0);
        assert_eq!(seq.spike_raster_sha256, par.spike_raster_sha256);
        assert_eq!(seq.work, par.work);

        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(&meta);
    }

    #[test]
    fn spread_stats_median_iqr_mad() {
        let s = SpreadStats::from_samples(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!((s.median - 3.0).abs() < 1e-12);
        assert!((s.iqr - 2.0).abs() < 1e-12);
        assert!((s.mad - 1.0).abs() < 1e-12);
    }
}
