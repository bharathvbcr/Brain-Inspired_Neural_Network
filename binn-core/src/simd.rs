//! SIMD cell math with native `x86_64` AVX2+FMA/SSE2 dispatch and
//! precomputed reciprocal time constants ([`PreparedTau`]).
//!
//! Public contracts match [`sparsl`]: `LANES == 8`, identical length-mismatch
//! panics, `tau == 0`/non-finite refusal, and `Tick > 2^24` refusal.

use crate::time::Tick;

pub use sparsl::{scalar_leak_integrate, LANES};

/// Largest integer `Tick` that is exactly representable as `f32`.
const MAX_EXACT_F32_TICK: Tick = 1 << 24;

#[inline]
fn tick_as_f32(dt: Tick) -> f32 {
    assert!(
        dt <= MAX_EXACT_F32_TICK,
        "Tick {dt} exceeds 2^24 and is not exactly representable as f32"
    );
    dt as f32
}

/// Refuse non-finite or zero `tau` before any division.
fn assert_tau_entries_scalar(tau: &[f32]) {
    for (i, &t) in tau.iter().enumerate() {
        assert!(
            t.is_finite() && t != 0.0,
            "tau[{i}] must be finite and non-zero, got {t}"
        );
    }
}

/// Validate `tau` entries are finite and non-zero, using SIMD fast-path on `x86_64`.
#[inline]
fn assert_tau_entries(tau: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` just confirmed AVX2 support on this CPU.
            if unsafe { x86_simd::all_tau_valid_avx2(tau) } {
                return;
            }
            assert_tau_entries_scalar(tau);
            return;
        }
    }
    assert_tau_entries_scalar(tau);
}

/// Validated, precomputed reciprocal membrane time constants (`1.0 / tau[i]`).
///
/// Construct once outside the simulation loop so [`simd_leak_integrate_prepared`]
/// avoids repeating the `O(N)` `tau` validation scan and per-element floating-point
/// division on every tick.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedTau {
    inv_tau: Vec<f32>,
}

impl PreparedTau {
    /// Validate every `tau[i]` is finite and non-zero, then precompute `1.0 / tau[i]`.
    ///
    /// Panics with the same message as [`simd_leak_integrate`] if any entry is
    /// zero, `NaN`, or infinite.
    pub fn new(tau: &[f32]) -> Self {
        assert_tau_entries(tau);
        let inv_tau = tau.iter().map(|&t| 1.0_f32 / t).collect();
        Self { inv_tau }
    }

    /// Number of cells covered by this prepared table.
    #[inline]
    pub fn len(&self) -> usize {
        self.inv_tau.len()
    }

    /// Returns `true` if there are zero cells.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inv_tau.is_empty()
    }

    /// Borrow the precomputed `1.0 / tau[i]` slice.
    #[inline]
    pub fn inv_tau(&self) -> &[f32] {
        &self.inv_tau
    }
}

/// One Euler step of the linear sub-threshold LIF dynamics
/// `τ dv/dt = −v + input`, i.e.
///
/// ```text
/// v ← v + (input − v) · (dt / τ)
/// ```
///
/// All slices must have the same length. `tau` entries must be finite and
/// non-zero. `dt` is the integer tick step, converted to `f32` for the update;
/// values above `2^24` are refused because they are not exactly representable
/// in `f32`.
///
/// On `x86_64`, runtime feature detection selects AVX2+FMA, AVX2, or baseline
/// SSE2 automatically. Other architectures delegate to [`sparsl::simd_leak_integrate`].
pub fn simd_leak_integrate(v: &mut [f32], input: &[f32], tau: &[f32], dt: Tick) {
    #[cfg(target_arch = "x86_64")]
    {
        let n = v.len();
        assert_eq!(input.len(), n, "input length must match v");
        assert_eq!(tau.len(), n, "tau length must match v");
        assert_tau_entries(tau);
        let dt_f = tick_as_f32(dt);
        if std::is_x86_feature_detected!("avx2") {
            if std::is_x86_feature_detected!("fma") {
                // SAFETY: `is_x86_feature_detected!` just confirmed both AVX2 and FMA on this CPU, and slice lengths match.
                unsafe { x86_simd::leak_integrate_avx2_fma(v, input, tau, dt_f) };
                return;
            }
            // SAFETY: `is_x86_feature_detected!("avx2")` just confirmed AVX2 on this CPU, and slice lengths match.
            unsafe { x86_simd::leak_integrate_avx2(v, input, tau, dt_f) };
            return;
        }
        // SAFETY: SSE2 is a baseline feature of every x86_64 target, and slice lengths match.
        unsafe { x86_simd::leak_integrate_sse2(v, input, tau, dt_f) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        sparsl::simd_leak_integrate(v, input, tau, dt);
    }
}

/// One Euler step of the linear sub-threshold LIF dynamics using pre-validated
/// reciprocal time constants [`PreparedTau`]:
///
/// ```text
/// v ← v + (input − v) · (dt · inv_tau)
/// ```
///
/// Avoids both the per-call `O(N)` `tau` validation scan and per-element
/// `dt / tau[i]` division. Results match [`scalar_leak_integrate`] within
/// `1e-6` on normal inputs.
pub fn simd_leak_integrate_prepared(v: &mut [f32], input: &[f32], tau: &PreparedTau, dt: Tick) {
    let n = v.len();
    assert_eq!(input.len(), n, "input length must match v");
    assert_eq!(tau.inv_tau.len(), n, "tau length must match v");
    let dt_f = tick_as_f32(dt);
    let inv_tau = &tau.inv_tau;

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            if std::is_x86_feature_detected!("fma") {
                // SAFETY: `is_x86_feature_detected!` just confirmed both AVX2 and FMA on this CPU, and slice lengths match.
                unsafe { x86_simd::leak_integrate_prepared_avx2_fma(v, input, inv_tau, dt_f) };
                return;
            }
            // SAFETY: `is_x86_feature_detected!("avx2")` just confirmed AVX2 on this CPU, and slice lengths match.
            unsafe { x86_simd::leak_integrate_prepared_avx2(v, input, inv_tau, dt_f) };
            return;
        }
        // SAFETY: SSE2 is a baseline feature of every x86_64 target, and slice lengths match.
        unsafe { x86_simd::leak_integrate_prepared_sse2(v, input, inv_tau, dt_f) };
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut i = 0;
        while i + LANES <= n {
            for k in 0..LANES {
                let idx = i + k;
                let alpha = dt_f * inv_tau[idx];
                v[idx] += (input[idx] - v[idx]) * alpha;
            }
            i += LANES;
        }
        while i < n {
            let alpha = dt_f * inv_tau[i];
            v[i] += (input[i] - v[i]) * alpha;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_simd {
    use std::arch::x86_64::{
        __m128, __m256, _mm256_add_ps, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_div_ps,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_mul_ps,
        _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_si256, _mm256_storeu_ps,
        _mm256_sub_ps, _mm_add_ps, _mm_div_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps,
        _mm_storeu_ps, _mm_sub_ps,
    };

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: invariant - `src` is a live reference to 8 contiguous f32 values and AVX2 is enabled by the caller.
    unsafe fn load8(src: &[f32; 8]) -> __m256 {
        // SAFETY: `src` is a live `&[f32; 8]`, so reading 32 unaligned bytes is in bounds.
        unsafe { _mm256_loadu_ps(src.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    // SAFETY: invariant - `dst` is a live exclusive reference to 8 contiguous f32 values and AVX2 is enabled by the caller.
    unsafe fn store8(dst: &mut [f32; 8], val: __m256) {
        // SAFETY: `dst` is a live `&mut [f32; 8]`, so writing 32 unaligned bytes is in bounds and unaliased.
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), val) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: invariant - `src` is a live reference to 4 contiguous f32 values and SSE2 is baseline on x86_64.
    unsafe fn load4(src: &[f32; 4]) -> __m128 {
        // SAFETY: `src` is a live `&[f32; 4]`, so reading 16 unaligned bytes is in bounds.
        unsafe { _mm_loadu_ps(src.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    // SAFETY: invariant - `dst` is a live exclusive reference to 4 contiguous f32 values and SSE2 is baseline on x86_64.
    unsafe fn store4(dst: &mut [f32; 4], val: __m128) {
        // SAFETY: `dst` is a live `&mut [f32; 4]`, so writing 16 unaligned bytes is in bounds and unaliased.
        unsafe { _mm_storeu_ps(dst.as_mut_ptr(), val) }
    }

    /// Returns `true` iff every entry in `tau` is finite and non-zero.
    ///
    /// An IEEE 754 `f32` is zero iff `(bits & 0x7fff_ffff) == 0`, and non-finite
    /// (Inf or NaN) iff `(bits & 0x7f80_0000) == 0x7f80_0000`.
    #[target_feature(enable = "avx2")]
    // SAFETY: invariant - caller verified AVX2 support via `is_x86_feature_detected!("avx2")`.
    pub(super) unsafe fn all_tau_valid_avx2(tau: &[f32]) -> bool {
        let abs_mask = _mm256_set1_epi32(0x7fff_ffff_u32 as i32);
        let exp_mask = _mm256_set1_epi32(0x7f80_0000_u32 as i32);
        let zero = _mm256_setzero_si256();
        let (chunks, tail) = tau.as_chunks::<8>();
        let mut any_bad = zero;
        for chunk in chunks {
            // SAFETY: `chunk` is a live `&[f32; 8]`, so loading 32 bytes as `__m256i` is in bounds.
            let bits = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
            let is_zero = _mm256_cmpeq_epi32(_mm256_and_si256(bits, abs_mask), zero);
            let is_nonfinite = _mm256_cmpeq_epi32(_mm256_and_si256(bits, exp_mask), exp_mask);
            any_bad = _mm256_or_si256(any_bad, _mm256_or_si256(is_zero, is_nonfinite));
        }
        if _mm256_movemask_epi8(any_bad) != 0 {
            return false;
        }
        tail.iter().all(|&t| t.is_finite() && t != 0.0)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    // SAFETY: invariant - caller verified AVX2+FMA support and equal slice lengths.
    pub(super) unsafe fn leak_integrate_avx2_fma(
        v: &mut [f32],
        input: &[f32],
        tau: &[f32],
        dt: f32,
    ) {
        let v_dt = _mm256_set1_ps(dt);
        let (v_chunks, v_tail) = v.as_chunks_mut::<8>();
        let (i_chunks, i_tail) = input.as_chunks::<8>();
        let (t_chunks, t_tail) = tau.as_chunks::<8>();
        for ((vc, ic), tc) in v_chunks.iter_mut().zip(i_chunks).zip(t_chunks) {
            // SAFETY: AVX2+FMA are enabled by this function's target_feature attribute and each chunk is 8 f32s.
            unsafe {
                let vv = load8(vc);
                let vi = load8(ic);
                let vt = load8(tc);
                let alpha = _mm256_div_ps(v_dt, vt);
                let diff = _mm256_sub_ps(vi, vv);
                let out = _mm256_fmadd_ps(diff, alpha, vv);
                store8(vc, out);
            }
        }
        for ((vv, &vi), &vt) in v_tail.iter_mut().zip(i_tail).zip(t_tail) {
            let alpha = dt / vt;
            *vv += (vi - *vv) * alpha;
        }
    }

    #[target_feature(enable = "avx2")]
    // SAFETY: invariant - caller verified AVX2 support and equal slice lengths.
    pub(super) unsafe fn leak_integrate_avx2(v: &mut [f32], input: &[f32], tau: &[f32], dt: f32) {
        let v_dt = _mm256_set1_ps(dt);
        let (v_chunks, v_tail) = v.as_chunks_mut::<8>();
        let (i_chunks, i_tail) = input.as_chunks::<8>();
        let (t_chunks, t_tail) = tau.as_chunks::<8>();
        for ((vc, ic), tc) in v_chunks.iter_mut().zip(i_chunks).zip(t_chunks) {
            // SAFETY: AVX2 is enabled by this function's target_feature attribute and each chunk is 8 f32s.
            unsafe {
                let vv = load8(vc);
                let vi = load8(ic);
                let vt = load8(tc);
                let alpha = _mm256_div_ps(v_dt, vt);
                let diff = _mm256_sub_ps(vi, vv);
                let out = _mm256_add_ps(vv, _mm256_mul_ps(diff, alpha));
                store8(vc, out);
            }
        }
        for ((vv, &vi), &vt) in v_tail.iter_mut().zip(i_tail).zip(t_tail) {
            let alpha = dt / vt;
            *vv += (vi - *vv) * alpha;
        }
    }

    #[target_feature(enable = "sse2")]
    // SAFETY: invariant - SSE2 is baseline on x86_64 and caller verified equal slice lengths.
    pub(super) unsafe fn leak_integrate_sse2(v: &mut [f32], input: &[f32], tau: &[f32], dt: f32) {
        let v_dt = _mm_set1_ps(dt);
        let (v_chunks, v_tail) = v.as_chunks_mut::<4>();
        let (i_chunks, i_tail) = input.as_chunks::<4>();
        let (t_chunks, t_tail) = tau.as_chunks::<4>();
        for ((vc, ic), tc) in v_chunks.iter_mut().zip(i_chunks).zip(t_chunks) {
            // SAFETY: SSE2 is enabled by this function's target_feature attribute and each chunk is 4 f32s.
            unsafe {
                let vv = load4(vc);
                let vi = load4(ic);
                let vt = load4(tc);
                let alpha = _mm_div_ps(v_dt, vt);
                let diff = _mm_sub_ps(vi, vv);
                let out = _mm_add_ps(vv, _mm_mul_ps(diff, alpha));
                store4(vc, out);
            }
        }
        for ((vv, &vi), &vt) in v_tail.iter_mut().zip(i_tail).zip(t_tail) {
            let alpha = dt / vt;
            *vv += (vi - *vv) * alpha;
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    // SAFETY: invariant - caller verified AVX2+FMA support and equal slice lengths.
    pub(super) unsafe fn leak_integrate_prepared_avx2_fma(
        v: &mut [f32],
        input: &[f32],
        inv_tau: &[f32],
        dt: f32,
    ) {
        let v_dt = _mm256_set1_ps(dt);
        let (v_chunks, v_tail) = v.as_chunks_mut::<8>();
        let (i_chunks, i_tail) = input.as_chunks::<8>();
        let (t_chunks, t_tail) = inv_tau.as_chunks::<8>();
        for ((vc, ic), tc) in v_chunks.iter_mut().zip(i_chunks).zip(t_chunks) {
            // SAFETY: AVX2+FMA are enabled by this function's target_feature attribute and each chunk is 8 f32s.
            unsafe {
                let vv = load8(vc);
                let vi = load8(ic);
                let v_inv = load8(tc);
                let alpha = _mm256_mul_ps(v_dt, v_inv);
                let diff = _mm256_sub_ps(vi, vv);
                let out = _mm256_fmadd_ps(diff, alpha, vv);
                store8(vc, out);
            }
        }
        for ((vv, &vi), &v_inv) in v_tail.iter_mut().zip(i_tail).zip(t_tail) {
            let alpha = dt * v_inv;
            *vv += (vi - *vv) * alpha;
        }
    }

    #[target_feature(enable = "avx2")]
    // SAFETY: invariant - caller verified AVX2 support and equal slice lengths.
    pub(super) unsafe fn leak_integrate_prepared_avx2(
        v: &mut [f32],
        input: &[f32],
        inv_tau: &[f32],
        dt: f32,
    ) {
        let v_dt = _mm256_set1_ps(dt);
        let (v_chunks, v_tail) = v.as_chunks_mut::<8>();
        let (i_chunks, i_tail) = input.as_chunks::<8>();
        let (t_chunks, t_tail) = inv_tau.as_chunks::<8>();
        for ((vc, ic), tc) in v_chunks.iter_mut().zip(i_chunks).zip(t_chunks) {
            // SAFETY: AVX2 is enabled by this function's target_feature attribute and each chunk is 8 f32s.
            unsafe {
                let vv = load8(vc);
                let vi = load8(ic);
                let v_inv = load8(tc);
                let alpha = _mm256_mul_ps(v_dt, v_inv);
                let diff = _mm256_sub_ps(vi, vv);
                let out = _mm256_add_ps(vv, _mm256_mul_ps(diff, alpha));
                store8(vc, out);
            }
        }
        for ((vv, &vi), &v_inv) in v_tail.iter_mut().zip(i_tail).zip(t_tail) {
            let alpha = dt * v_inv;
            *vv += (vi - *vv) * alpha;
        }
    }

    #[target_feature(enable = "sse2")]
    // SAFETY: invariant - SSE2 is baseline on x86_64 and caller verified equal slice lengths.
    pub(super) unsafe fn leak_integrate_prepared_sse2(
        v: &mut [f32],
        input: &[f32],
        inv_tau: &[f32],
        dt: f32,
    ) {
        let v_dt = _mm_set1_ps(dt);
        let (v_chunks, v_tail) = v.as_chunks_mut::<4>();
        let (i_chunks, i_tail) = input.as_chunks::<4>();
        let (t_chunks, t_tail) = inv_tau.as_chunks::<4>();
        for ((vc, ic), tc) in v_chunks.iter_mut().zip(i_chunks).zip(t_chunks) {
            // SAFETY: SSE2 is enabled by this function's target_feature attribute and each chunk is 4 f32s.
            unsafe {
                let vv = load4(vc);
                let vi = load4(ic);
                let v_inv = load4(tc);
                let alpha = _mm_mul_ps(v_dt, v_inv);
                let diff = _mm_sub_ps(vi, vv);
                let out = _mm_add_ps(vv, _mm_mul_ps(diff, alpha));
                store4(vc, out);
            }
        }
        for ((vv, &vi), &v_inv) in v_tail.iter_mut().zip(i_tail).zip(t_tail) {
            let alpha = dt * v_inv;
            *vv += (vi - *vv) * alpha;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        scalar_leak_integrate, simd_leak_integrate, simd_leak_integrate_prepared, PreparedTau,
        LANES,
    };
    use crate::rng::Rng;
    use crate::time::Tick;

    const ATOL: f32 = 1e-6;

    fn assert_close(a: &[f32], b: &[f32], atol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            let err = (x - y).abs();
            assert!(
                err <= atol,
                "mismatch at {i}: simd={x} scalar={y} err={err} atol={atol}"
            );
        }
    }

    fn random_inputs(n: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Tick) {
        let mut rng = Rng::new(seed);
        let v: Vec<f32> = (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let input: Vec<f32> = (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let tau: Vec<f32> = (0..n).map(|_| 0.5 + rng.next_f32() * 4.0).collect();
        let dt = (1 + rng.gen_index(4)) as Tick;
        (v, input, tau, dt)
    }

    #[test]
    fn simd_matches_scalar_random() {
        for &n in &[0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1024, 1024 + 3] {
            let (v0, input, tau, dt) = random_inputs(n, 0x51_4D_44_00 + n as u64);
            let mut v_simd = v0.clone();
            let mut v_scalar = v0;
            simd_leak_integrate(&mut v_simd, &input, &tau, dt);
            scalar_leak_integrate(&mut v_scalar, &input, &tau, dt);
            assert_close(&v_simd, &v_scalar, ATOL);
        }
    }

    #[test]
    fn simd_matches_scalar_many_seeds() {
        for seed in 0..32u64 {
            let n = 257;
            let (v0, input, tau, dt) = random_inputs(n, seed ^ 0xB177_C0DE);
            let mut v_simd = v0.clone();
            let mut v_scalar = v0;
            simd_leak_integrate(&mut v_simd, &input, &tau, dt);
            scalar_leak_integrate(&mut v_scalar, &input, &tau, dt);
            assert_close(&v_simd, &v_scalar, ATOL);
        }
    }

    #[test]
    fn prepared_tau_matches_scalar_random_and_many_seeds() {
        for &n in &[0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257, 1024 + 5] {
            let (v0, input, tau, dt) = random_inputs(n, 0x50_52_45_50 + n as u64);
            let prepared = PreparedTau::new(&tau);
            assert_eq!(prepared.len(), n);
            assert_eq!(prepared.is_empty(), n == 0);
            let mut v_prep = v0.clone();
            let mut v_scalar = v0;
            simd_leak_integrate_prepared(&mut v_prep, &input, &prepared, dt);
            scalar_leak_integrate(&mut v_scalar, &input, &tau, dt);
            assert_close(&v_prep, &v_scalar, ATOL);
        }

        for seed in 0..32u64 {
            let n = 259;
            let (v0, input, tau, dt) = random_inputs(n, seed ^ 0xCAFE_BABE);
            let prepared = PreparedTau::new(&tau);
            let mut v_prep = v0.clone();
            let mut v_scalar = v0;
            simd_leak_integrate_prepared(&mut v_prep, &input, &prepared, dt);
            scalar_leak_integrate(&mut v_scalar, &input, &tau, dt);
            assert_close(&v_prep, &v_scalar, ATOL);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_fallback_paths_match_scalar() {
        for &n in &[0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 65] {
            let (v0, input, tau, dt) = random_inputs(n, 0x86_64_00 + n as u64);
            let prepared = PreparedTau::new(&tau);
            let mut v_scalar = v0.clone();
            scalar_leak_integrate(&mut v_scalar, &input, &tau, dt);

            let mut v_sse2 = v0.clone();
            // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
            unsafe { super::x86_simd::leak_integrate_sse2(&mut v_sse2, &input, &tau, dt as f32) };
            assert_close(&v_sse2, &v_scalar, ATOL);

            let mut v_prep_sse2 = v0.clone();
            // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
            unsafe {
                super::x86_simd::leak_integrate_prepared_sse2(
                    &mut v_prep_sse2,
                    &input,
                    prepared.inv_tau(),
                    dt as f32,
                );
            }
            assert_close(&v_prep_sse2, &v_scalar, ATOL);

            if std::is_x86_feature_detected!("avx2") {
                let mut v_avx2 = v0.clone();
                // SAFETY: `is_x86_feature_detected!("avx2")` confirmed AVX2 and slice lengths match.
                unsafe {
                    super::x86_simd::leak_integrate_avx2(&mut v_avx2, &input, &tau, dt as f32);
                }
                assert_close(&v_avx2, &v_scalar, ATOL);

                let mut v_prep_avx2 = v0.clone();
                // SAFETY: `is_x86_feature_detected!("avx2")` confirmed AVX2 and slice lengths match.
                unsafe {
                    super::x86_simd::leak_integrate_prepared_avx2(
                        &mut v_prep_avx2,
                        &input,
                        prepared.inv_tau(),
                        dt as f32,
                    );
                }
                assert_close(&v_prep_avx2, &v_scalar, ATOL);
            }
        }
    }

    #[test]
    fn lanes_constant_is_eight() {
        assert_eq!(LANES, 8);
    }

    #[test]
    #[should_panic(expected = "input length must match v")]
    fn rejects_input_len_mismatch() {
        let mut v = [0.0f32; 4];
        simd_leak_integrate(&mut v, &[0.0; 3], &[1.0; 4], 1);
    }

    #[test]
    #[should_panic(expected = "tau[0] must be finite and non-zero")]
    fn simd_refuses_tau_zero() {
        let mut v = [0.0f32; 1];
        simd_leak_integrate(&mut v, &[1.0], &[0.0], 1);
    }

    #[test]
    #[should_panic(expected = "tau[9] must be finite and non-zero")]
    fn simd_refuses_tau_neg_zero_in_tail() {
        let mut v = [0.0f32; 10];
        let input = [1.0f32; 10];
        let mut tau = [1.0f32; 10];
        tau[9] = -0.0;
        simd_leak_integrate(&mut v, &input, &tau, 1);
    }

    #[test]
    #[should_panic(expected = "tau[8] must be finite and non-zero")]
    fn prepared_tau_refuses_nan() {
        let mut tau = [1.0f32; 16];
        tau[8] = f32::NAN;
        let _ = PreparedTau::new(&tau);
    }

    #[test]
    #[should_panic(expected = "tau[3] must be finite and non-zero")]
    fn prepared_tau_refuses_inf() {
        let mut tau = [1.0f32; 16];
        tau[3] = f32::INFINITY;
        let _ = PreparedTau::new(&tau);
    }

    #[test]
    #[should_panic(expected = "tau length must match v")]
    fn prepared_rejects_tau_len_mismatch() {
        let mut v = [0.0f32; 4];
        let prepared = PreparedTau::new(&[1.0; 3]);
        simd_leak_integrate_prepared(&mut v, &[0.0; 4], &prepared, 1);
    }

    #[test]
    #[should_panic(expected = "exceeds 2^24")]
    fn simd_refuses_tick_past_exact_f32() {
        let mut v = [0.0f32; 1];
        simd_leak_integrate(&mut v, &[1.0], &[1.0], (1 << 24) + 1);
    }

    #[test]
    #[should_panic(expected = "exceeds 2^24")]
    fn prepared_refuses_tick_past_exact_f32() {
        let mut v = [0.0f32; 1];
        let prepared = PreparedTau::new(&[1.0]);
        simd_leak_integrate_prepared(&mut v, &[1.0], &prepared, (1 << 24) + 1);
    }
}
