//! Wiring prior: role/position → CSR (U08).

use std::ops::Range;

use binn_core::{Csr, Rng};
use binn_engine::CellId;

/// Functional role of an area in the wiring prior.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AreaRole {
    /// Primarily local; minimal long-range fan-out.
    Sensory = 1,
    /// Default recurrent association area.
    Association = 2,
    /// Slightly elevated inter-area probability (still locality-dominated).
    Hub = 3,
}

/// Position of an area within the prior's area list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pos {
    /// Index into [`WiringPrior::areas`].
    pub area_index: usize,
}

impl Pos {
    /// Position at `area_index`.
    #[inline]
    pub fn new(area_index: usize) -> Self {
        Self { area_index }
    }
}

/// Compact description of multi-area random connectivity.
#[derive(Clone, Debug)]
pub struct WiringPrior {
    /// RNG seed (GC3 / determinism).
    pub seed: u64,
    /// Contiguous cell ranges, one per area (non-overlapping, covering `0..n`).
    pub areas: Vec<Range<CellId>>,
    /// Directed edge probability within an area.
    pub p_intra: f32,
    /// Directed edge probability across areas (base; role may modulate).
    pub p_inter: f32,
    /// Hard per-cell fan-out bound used by the scalable sampler.
    pub max_fan_out: usize,
}

impl WiringPrior {
    /// Prior over `areas` with the given edge probabilities.
    pub fn new(seed: u64, areas: Vec<Range<CellId>>, p_intra: f32, p_inter: f32) -> Self {
        assert!(!areas.is_empty(), "wiring prior requires at least one area");
        assert!((0.0..=1.0).contains(&p_intra), "p_intra must be in [0, 1]");
        assert!((0.0..=1.0).contains(&p_inter), "p_inter must be in [0, 1]");
        Self {
            seed,
            areas,
            p_intra,
            p_inter,
            max_fan_out: 256,
        }
    }

    /// Override the default per-cell fan-out bound.
    pub fn with_max_fan_out(mut self, max_fan_out: usize) -> Self {
        assert!(max_fan_out > 0, "max_fan_out must be positive");
        self.max_fan_out = max_fan_out;
        self
    }

    /// Total cell count (end of last area range).
    pub fn num_cells(&self) -> usize {
        self.areas.iter().map(|r| r.end as usize).max().unwrap_or(0)
    }

    /// Area index containing `cell`, if any.
    pub fn area_of(&self, cell: CellId) -> Option<usize> {
        self.areas.iter().position(|r| r.contains(&cell))
    }
}

const NO_AREA: u32 = u32::MAX;

struct SeenSet {
    stamps: Vec<u32>,
    gen_id: u32,
}

impl SeenSet {
    fn with_capacity(n: usize) -> Self {
        Self {
            stamps: vec![0; n],
            gen_id: 0,
        }
    }

    #[inline]
    fn begin(&mut self) {
        self.gen_id = self.gen_id.wrapping_add(1);
        if self.gen_id == 0 {
            self.stamps.fill(0);
            self.gen_id = 1;
        }
    }

    #[inline]
    fn insert(&mut self, candidate: CellId) -> bool {
        let idx = candidate as usize;
        if self.stamps[idx] == self.gen_id {
            false
        } else {
            self.stamps[idx] = self.gen_id;
            true
        }
    }
}

fn build_cell_area_table(prior: &WiringPrior, min_len: usize) -> Vec<u32> {
    let table_len = prior.num_cells().max(min_len);
    let mut table = vec![NO_AREA; table_len];
    // Iterate in reverse so the earliest area in `prior.areas` wins on overlap,
    // matching `prior.areas.iter().position(|r| r.contains(&cell))` identically.
    for (area_idx, range) in prior.areas.iter().enumerate().rev() {
        let start = (range.start as usize).min(table_len);
        let end = (range.end as usize).min(table_len);
        let tag = u32::try_from(area_idx).expect("area index exceeds u32::MAX - 1");
        debug_assert_ne!(tag, NO_AREA);
        table[start..end].fill(tag);
    }
    table
}

/// Remote-target sampling strategy used by [`wire_with_sampler`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WiringSampler {
    /// Sample remote targets directly from the complement index range via
    /// Floyd sampling in `O(take)` time with zero range rejections.
    #[default]
    DirectComplement,
    /// Legacy rejection sampling over `0..n` for bit-for-bit replay of
    /// historical GC3 ChaCha12 draw sequences.
    LegacyRejection,
}

/// Generate directed CSR connectivity from a wiring prior.
///
/// `role` and `pos` modulate outgoing density for the area at `pos` (hubs a bit
/// more global, sensory more local). Expected probability-derived degrees are
/// capped by [`WiringPrior::max_fan_out`], so generation is O(N * fan-out)
/// rather than enumerating all O(N²) candidate pairs.
///
/// Uses [`WiringSampler::DirectComplement`]. Call [`wire_with_sampler`] with
/// [`WiringSampler::LegacyRejection`] when reproducing historical GC3 seed
/// draw sequences bit-for-bit.
///
/// Same `(role, pos, prior.seed, prior.areas, prior.p_*)` always yields an
/// identical CSR (GC3).
pub fn wire(role: AreaRole, pos: Pos, prior: &WiringPrior) -> Csr {
    wire_with_sampler(role, pos, prior, WiringSampler::DirectComplement)
}

/// Generate directed CSR connectivity from a wiring prior using an explicit
/// [`WiringSampler`].
///
/// Pre-computes per-area degree budgets and exact `nnz` so `col` is allocated
/// once with exact capacity (`col.capacity() == csr.nnz()`).
pub fn wire_with_sampler(
    role: AreaRole,
    pos: Pos,
    prior: &WiringPrior,
    sampler: WiringSampler,
) -> Csr {
    assert!(
        pos.area_index < prior.areas.len(),
        "pos.area_index {} out of range ({} areas)",
        pos.area_index,
        prior.areas.len()
    );

    let n = prior.num_cells();
    let seed = prior.seed
        ^ ((role as u64) << 48)
        ^ ((pos.area_index as u64) << 32)
        ^ ((prior.areas.len() as u64) << 16);
    let mut rng = Rng::new(seed);

    // Role modulation applies to edges that touch the area at `pos`.
    let (p_intra_touch, p_inter_touch) = match role {
        AreaRole::Sensory => (prior.p_intra.min(1.0), prior.p_inter * 0.5),
        AreaRole::Association => (prior.p_intra, prior.p_inter),
        AreaRole::Hub => (
            prior.p_intra,
            (prior.p_inter * 1.5).min(prior.p_intra * 0.25),
        ),
    };

    let cell_area = build_cell_area_table(prior, n);

    // Pre-compute `(take_local, take_remote)` once per area.
    let area_budgets: Vec<(usize, usize)> = prior
        .areas
        .iter()
        .enumerate()
        .map(|(area_idx, local)| {
            let local_candidates = local.len().saturating_sub(1);
            let remote_candidates = n.saturating_sub(local.len());
            let touches_focus = area_idx == pos.area_index;
            let p_local = if touches_focus {
                p_intra_touch
            } else {
                prior.p_intra
            };
            let p_remote = if touches_focus {
                p_inter_touch
            } else {
                prior.p_inter
            };
            let expected_local = p_local as f64 * local_candidates as f64;
            let expected_remote = p_remote as f64 * remote_candidates as f64;
            degree_budget(
                expected_local,
                expected_remote,
                prior.max_fan_out,
                local_candidates,
                remote_candidates,
            )
        })
        .collect();

    // Sum exact edge count across `cell_area` (preserving `NO_AREA` gaps and
    // earliest-area-wins overlap precedence from `build_cell_area_table`).
    let mut exact_nnz = 0usize;
    for &pre_area_tag in &cell_area {
        if pre_area_tag == NO_AREA {
            continue;
        }
        let (take_local, take_remote) = area_budgets[pre_area_tag as usize];
        let row_edges = take_local
            .checked_add(take_remote)
            .expect("CSR row degree overflow");
        exact_nnz = exact_nnz
            .checked_add(row_edges)
            .expect("CSR adjacency count overflow");
    }
    u32::try_from(exact_nnz).expect("CSR adjacency offset overflowed u32");

    let mut seen = SeenSet::with_capacity(n);
    let mut row_ptr = Vec::with_capacity(n.checked_add(1).expect("CSR row_ptr overflow"));
    let mut col = Vec::with_capacity(exact_nnz);
    let mut max_col_width = n;
    row_ptr.push(0);

    for (pre, &pre_area_tag) in cell_area.iter().enumerate() {
        if pre_area_tag == NO_AREA {
            row_ptr.push(u32::try_from(col.len()).expect("CSR adjacency offset overflowed u32"));
            continue;
        }
        let pre_area = pre_area_tag as usize;
        let pre_id = pre as CellId;
        let local = &prior.areas[pre_area];
        let (take_local, take_remote) = area_budgets[pre_area];

        let row_start = col.len();
        sample_range_excluding(local, pre_id, take_local, &mut rng, &mut seen, &mut col);
        match sampler {
            WiringSampler::DirectComplement => {
                sample_outside_range_direct(n, local, take_remote, &mut rng, &mut seen, &mut col);
            }
            WiringSampler::LegacyRejection => {
                sample_outside_range(n, local, take_remote, &mut rng, &mut seen, &mut col);
            }
        }
        col[row_start..].sort_unstable();
        if let Some(&last) = col[row_start..].last() {
            max_col_width = max_col_width.max(last as usize + 1);
        }
        row_ptr.push(u32::try_from(col.len()).expect("CSR adjacency offset overflowed u32"));
    }

    debug_assert_eq!(col.len(), exact_nnz);

    Csr::from_parts_with_ncols(row_ptr, col, max_col_width)
        .expect("wire produced structurally valid sorted CSR")
}

fn degree_budget(
    expected_local: f64,
    expected_remote: f64,
    cap: usize,
    local_candidates: usize,
    remote_candidates: usize,
) -> (usize, usize) {
    let total = expected_local + expected_remote;
    if total == 0.0 {
        return (0, 0);
    }
    let scale = (cap as f64 / total).min(1.0);
    let local = (expected_local * scale).round() as usize;
    let remote = (expected_remote * scale).round() as usize;
    let mut local = local.min(local_candidates);
    let mut remote = remote.min(remote_candidates);
    while local + remote > cap {
        if remote > local {
            remote -= 1;
        } else {
            local -= 1;
        }
    }
    (local, remote)
}

fn sample_range_excluding(
    range: &Range<CellId>,
    excluded: CellId,
    take: usize,
    rng: &mut Rng,
    seen: &mut SeenSet,
    out: &mut Vec<CellId>,
) {
    let candidates = range
        .len()
        .saturating_sub(usize::from(range.contains(&excluded)));
    sample_unique(
        take.min(candidates),
        seen,
        out,
        || range.start + rng.gen_index(range.len()) as CellId,
        |candidate| candidate != excluded,
    );
}

#[inline]
fn map_complement_index(idx: usize, excl_start: usize, excl_len: usize) -> CellId {
    if idx < excl_start {
        idx as CellId
    } else {
        (idx + excl_len) as CellId
    }
}

fn sample_outside_range_direct(
    n: usize,
    excluded: &Range<CellId>,
    take: usize,
    rng: &mut Rng,
    seen: &mut SeenSet,
    out: &mut Vec<CellId>,
) {
    let excl_start = (excluded.start as usize).min(n);
    let excl_end = (excluded.end as usize).min(n).max(excl_start);
    let excl_len = excl_end - excl_start;
    let candidates = n - excl_len;
    let take = take.min(candidates);
    if take == 0 {
        return;
    }

    // Floyd's algorithm over `0..candidates` mapped bijectively onto
    // `(0..n) \ (excl_start..excl_end)`: O(take) draws, zero rejections,
    // zero duplicate retries.
    seen.begin();
    for j in (candidates - take)..candidates {
        let draw = rng.gen_index(j + 1);
        let mapped_draw = map_complement_index(draw, excl_start, excl_len);
        let chosen = if seen.insert(mapped_draw) {
            mapped_draw
        } else {
            let mapped_j = map_complement_index(j, excl_start, excl_len);
            let inserted = seen.insert(mapped_j);
            debug_assert!(inserted, "Floyd fallback index must be unseen");
            mapped_j
        };
        out.push(chosen);
    }
}

fn sample_outside_range(
    n: usize,
    excluded: &Range<CellId>,
    take: usize,
    rng: &mut Rng,
    seen: &mut SeenSet,
    out: &mut Vec<CellId>,
) {
    let candidates = n.saturating_sub(excluded.len());
    sample_unique(
        take.min(candidates),
        seen,
        out,
        || rng.gen_index(n) as CellId,
        |candidate| !excluded.contains(&candidate),
    );
}

fn sample_unique(
    take: usize,
    seen: &mut SeenSet,
    out: &mut Vec<CellId>,
    mut draw: impl FnMut() -> CellId,
    mut eligible: impl FnMut(CellId) -> bool,
) {
    if take == 0 {
        return;
    }
    seen.begin();
    let start_len = out.len();
    while out.len() - start_len < take {
        let candidate = draw();
        if eligible(candidate) && seen.insert(candidate) {
            out.push(candidate);
        }
    }
}

/// Fraction of directed edges whose endpoints lie in the same area.
pub fn intra_area_edge_fraction(conn: &Csr, prior: &WiringPrior) -> f32 {
    let total = conn.nnz();
    if total == 0 {
        return 1.0;
    }
    let cell_area = build_cell_area_table(prior, conn.nrows().max(conn.ncols()));
    let mut intra = 0usize;
    for pre in 0..conn.nrows() {
        let start = conn.row_ptr[pre] as usize;
        let end = conn.row_ptr[pre + 1] as usize;
        if start == end {
            continue;
        }
        let pre_area = cell_area.get(pre).copied().unwrap_or(NO_AREA);
        if pre_area == NO_AREA {
            continue;
        }
        for &post in &conn.col[start..end] {
            if cell_area.get(post as usize).copied() == Some(pre_area) {
                intra += 1;
            }
        }
    }
    intra as f32 / total as f32
}

/// Fraction of routed synaptic deliveries that remain within an area for a
/// disclosed presynaptic spike workload.
pub fn intra_area_event_fraction(
    conn: &Csr,
    prior: &WiringPrior,
    presynaptic_spikes: &[u64],
) -> f64 {
    assert_eq!(presynaptic_spikes.len(), conn.nrows());
    let cell_area = build_cell_area_table(prior, conn.nrows().max(conn.ncols()));
    let mut intra = 0u128;
    let mut total = 0u128;
    for (pre, &spk) in presynaptic_spikes.iter().enumerate() {
        let start = conn.row_ptr[pre] as usize;
        let end = conn.row_ptr[pre + 1] as usize;
        let deg = end - start;
        if deg == 0 || spk == 0 {
            continue;
        }
        let events = spk as u128;
        total += events * (deg as u128);
        let pre_area = cell_area.get(pre).copied().unwrap_or(NO_AREA);
        if pre_area == NO_AREA {
            continue;
        }
        let mut row_intra = 0usize;
        for &post in &conn.col[start..end] {
            if cell_area.get(post as usize).copied() == Some(pre_area) {
                row_intra += 1;
            }
        }
        intra += events * (row_intra as u128);
    }
    if total == 0 {
        1.0
    } else {
        intra as f64 / total as f64
    }
}

#[cfg(test)]
mod parity_tests {
    use super::*;

    fn wire_naive_reference(role: AreaRole, pos: Pos, prior: &WiringPrior) -> Csr {
        let n = prior.num_cells();
        let seed = prior.seed
            ^ ((role as u64) << 48)
            ^ ((pos.area_index as u64) << 32)
            ^ ((prior.areas.len() as u64) << 16);
        let mut rng = Rng::new(seed);
        let (p_intra_touch, p_inter_touch) = match role {
            AreaRole::Sensory => (prior.p_intra.min(1.0), prior.p_inter * 0.5),
            AreaRole::Association => (prior.p_intra, prior.p_inter),
            AreaRole::Hub => (
                prior.p_intra,
                (prior.p_inter * 1.5).min(prior.p_intra * 0.25),
            ),
        };
        let mut rows: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (pre, row) in rows.iter_mut().enumerate() {
            let pre_id = pre as CellId;
            let Some(pre_area) = prior.area_of(pre_id) else {
                continue;
            };
            let local = &prior.areas[pre_area];
            let local_candidates = local.len().saturating_sub(1);
            let remote_candidates = n.saturating_sub(local.len());
            let touches_focus = pre_area == pos.area_index;
            let p_local = if touches_focus {
                p_intra_touch
            } else {
                prior.p_intra
            };
            let p_remote = if touches_focus {
                p_inter_touch
            } else {
                prior.p_inter
            };
            let (take_local, take_remote) = degree_budget(
                p_local as f64 * local_candidates as f64,
                p_remote as f64 * remote_candidates as f64,
                prior.max_fan_out,
                local_candidates,
                remote_candidates,
            );
            let local_take = take_local.min(
                local
                    .len()
                    .saturating_sub(usize::from(local.contains(&pre_id))),
            );
            let s0 = row.len();
            while row.len() - s0 < local_take {
                let c = local.start + rng.gen_index(local.len()) as CellId;
                if c != pre_id && !row[s0..].contains(&c) {
                    row.push(c);
                }
            }
            let remote_take = take_remote.min(n.saturating_sub(local.len()));
            let s1 = row.len();
            while row.len() - s1 < remote_take {
                let c = rng.gen_index(n) as CellId;
                if !local.contains(&c) && !row[s1..].contains(&c) {
                    row.push(c);
                }
            }
            row.sort_unstable();
        }
        Csr::from_adjacency(&rows)
    }

    #[test]
    fn wire_and_fractions_match_naive_reference_bit_for_bit() {
        // Includes gapped cell ids (10..15 unmapped) and high collision density.
        let areas = vec![0..10u32, 15..95u32, 95..140u32];
        let mut checked = 0usize;
        for seed in [1u64, 42, 0xDEAD_BEEF] {
            let prior = WiringPrior::new(seed, areas.clone(), 0.75, 0.35).with_max_fan_out(64);
            for role in [AreaRole::Sensory, AreaRole::Association, AreaRole::Hub] {
                for area_idx in 0..areas.len() {
                    let got = wire_with_sampler(
                        role,
                        Pos::new(area_idx),
                        &prior,
                        WiringSampler::LegacyRejection,
                    );
                    let exp = wire_naive_reference(role, Pos::new(area_idx), &prior);
                    assert_eq!(got, exp, "CSR mismatch for role={role:?} area={area_idx}");
                    assert_eq!(
                        got.col.capacity(),
                        got.nnz(),
                        "col buffer must have exact nnz capacity for role={role:?} area={area_idx}"
                    );

                    let ref_intra_edges = got
                        .edges()
                        .filter(|&(pre, post)| {
                            prior.area_of(pre) == prior.area_of(post)
                                && prior.area_of(pre).is_some()
                        })
                        .count();
                    let ref_edge_frac = ref_intra_edges as f32 / got.nnz() as f32;
                    assert_eq!(
                        intra_area_edge_fraction(&got, &prior).to_bits(),
                        ref_edge_frac.to_bits()
                    );

                    let spikes: Vec<u64> = (0..got.nrows()).map(|i| (i as u64 % 5) + 1).collect();
                    let mut ref_ev_intra = 0u128;
                    let mut ref_ev_total = 0u128;
                    for (pre, post) in got.edges() {
                        let ev = spikes[pre as usize] as u128;
                        ref_ev_total += ev;
                        if prior.area_of(pre) == prior.area_of(post) && prior.area_of(pre).is_some()
                        {
                            ref_ev_intra += ev;
                        }
                    }
                    let ref_ev_frac = ref_ev_intra as f64 / ref_ev_total as f64;
                    assert_eq!(
                        intra_area_event_fraction(&got, &prior, &spikes).to_bits(),
                        ref_ev_frac.to_bits()
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 27);
    }

    #[test]
    fn direct_complement_matches_legacy_degrees_and_exact_capacity() {
        let areas = vec![0..10u32, 15..95u32, 95..140u32];
        for seed in [1u64, 42, 0xDEAD_BEEF] {
            let prior = WiringPrior::new(seed, areas.clone(), 0.75, 0.35).with_max_fan_out(64);
            for role in [AreaRole::Sensory, AreaRole::Association, AreaRole::Hub] {
                for area_idx in 0..areas.len() {
                    let direct = wire(role, Pos::new(area_idx), &prior);
                    let direct_again = wire_with_sampler(
                        role,
                        Pos::new(area_idx),
                        &prior,
                        WiringSampler::DirectComplement,
                    );
                    let legacy = wire_with_sampler(
                        role,
                        Pos::new(area_idx),
                        &prior,
                        WiringSampler::LegacyRejection,
                    );

                    assert_eq!(
                        direct, direct_again,
                        "DirectComplement must be deterministic"
                    );
                    assert_eq!(direct.nrows(), legacy.nrows());
                    assert_eq!(direct.ncols(), legacy.ncols());
                    assert_eq!(direct.nnz(), legacy.nnz());
                    assert_eq!(
                        direct.row_ptr, legacy.row_ptr,
                        "per-row degree must match LegacyRejection exactly"
                    );
                    assert_eq!(
                        direct.col.capacity(),
                        direct.nnz(),
                        "DirectComplement must allocate exact nnz capacity"
                    );

                    for row in 0..direct.nrows() {
                        let cols = direct.row_cols(row);
                        assert!(
                            cols.windows(2).all(|w| w[0] < w[1]),
                            "row {row} not strictly sorted"
                        );
                        assert!(!cols.contains(&(row as CellId)), "self-loop in row {row}");
                    }

                    assert_eq!(
                        intra_area_edge_fraction(&direct, &prior).to_bits(),
                        intra_area_edge_fraction(&legacy, &prior).to_bits(),
                        "intra-area edge fraction must match LegacyRejection"
                    );
                }
            }
        }
    }

    #[test]
    fn direct_complement_handles_boundary_and_overlap_cases() {
        // 1. Single area covering 0..n (candidates == 0 for remote sampling).
        #[allow(clippy::single_range_in_vec_init)]
        let single = WiringPrior::new(7, vec![0..32u32], 0.25, 0.50).with_max_fan_out(16);
        let csr_single = wire(AreaRole::Association, Pos::new(0), &single);
        assert_eq!(csr_single.col.capacity(), csr_single.nnz());
        assert_eq!(intra_area_edge_fraction(&csr_single, &single), 1.0);

        // 2. Zero edges (take == 0 for both local and remote).
        let zero = WiringPrior::new(8, vec![0..16u32, 16..32u32], 0.0, 0.0).with_max_fan_out(16);
        let csr_zero = wire(AreaRole::Association, Pos::new(0), &zero);
        assert_eq!(csr_zero.nnz(), 0);
        assert_eq!(csr_zero.col.capacity(), 0);

        // 3. Full complement (take == candidates): p_intra = 0.0, p_inter = 1.0.
        let full_remote =
            WiringPrior::new(9, vec![0..4u32, 4..20u32, 20..26u32], 0.0, 1.0).with_max_fan_out(64);
        let csr_full = wire(AreaRole::Association, Pos::new(1), &full_remote);
        assert_eq!(csr_full.col.capacity(), csr_full.nnz());
        // Row 5 (in area 1: 4..20) must connect to all 10 complement cells: 0..4 and 20..26.
        let expected_complement: Vec<CellId> = (0..4u32).chain(20..26u32).collect();
        assert_eq!(csr_full.row_cols(5), expected_complement.as_slice());

        // 4. Overlapping areas preserve earliest-area-wins precedence and exact capacity.
        let overlap = WiringPrior::new(10, vec![0..10u32, 5..20u32], 0.4, 0.3).with_max_fan_out(32);
        let direct_ov = wire(AreaRole::Association, Pos::new(0), &overlap);
        let legacy_ov = wire_with_sampler(
            AreaRole::Association,
            Pos::new(0),
            &overlap,
            WiringSampler::LegacyRejection,
        );
        assert_eq!(direct_ov.row_ptr, legacy_ov.row_ptr);
        assert_eq!(direct_ov.col.capacity(), direct_ov.nnz());
        assert_eq!(legacy_ov.col.capacity(), legacy_ov.nnz());
    }

    #[test]
    fn sparse_hub_compose_csr_allocates_exact_column_capacity() {
        let hub = crate::Hub::with_central_hub(4, 500, 16);
        let csr = hub.compose_csr(0xA0B0_0002, 0.02, 0.002);
        assert!(csr.nnz() > 0);
        assert_eq!(
            csr.col.capacity(),
            csr.nnz(),
            "sparse Hub::compose_csr must not over-allocate col buffer"
        );
    }
}
