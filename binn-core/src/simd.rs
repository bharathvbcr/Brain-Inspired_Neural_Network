//! SIMD cell math — shares `tau == 0` refusal, `Tick→f32` exactness, and lane
//! width with [`sparsl`], with runtime-dispatched `x86_64` AVX2+FMA kernels
//! and a pre-validated [`PreparedTau`] reciprocal API (staged for upstreaming
//! into `sparsl`).

use crate::time::Tick;

pub use sparsl::{scalar_leak_integrate, LANES};

/// Largest integer `Tick` that is exactly representable as `f32` (matches `sparsl`).
const MAX_EXACT_F32_TICK: Tick = 1 << 24;

#[inline]
fn tick_as_f32(dt: Tick) -> f32 {
    assert!(
        dt <= MAX_EXACT_F32_TICK,
        "Tick {dt} exceeds 2^24 and is not exactly representable as f32"
    );
    dt as f32
}

/// Refuse non-finite or zero `tau` before any division (exact `sparsl` contract).
fn assert_tau_entries(tau: &[f32]) {
    for (i, &t) in tau.iter().enumerate() {
        assert!(
            t.is_finite() && t != 0.0,
            "tau[{i}] must be finite and non-zero, got {t}"
        );
    }
}

/// Pre-validated reciprocal time constants `1.0 / tau[i]` for repeated
/// [`simd_leak_integrate_prepared`] calls without per-call `O(N)` validation
/// or per-element floating-point division.
#[derive(Clone, Debug)]
pub struct PreparedTau {
    inv_tau: Vec<f32>,
}

impl PreparedTau {
    /// Validates that every `tau[i]` is finite and non-zero (matching
    /// [`simd_leak_integrate`]'s panic contract) and precomputes `1.0 / tau[i]`.
    pub fn new(tau: &[f32]) -> Self {
        assert_tau_entries(tau);
        let inv_tau: Vec<f32> = tau.iter().map(|&t| 1.0_f32 / t).collect();
        Self { inv_tau }
    }

    /// Number of cells covered by this prepared table.
    pub fn len(&self) -> usize {
        self.inv_tau.len()
    }

    /// Whether the prepared table is empty.
    pub fn is_empty(&self) -> bool {
        self.inv_tau.is_empty()
    }

    /// Precomputed reciprocals `1.0 / tau[i]`.
    pub fn inv_tau(&self) -> &[f32] {
        &self.inv_tau
    }
}

/// One Euler step of linear sub-threshold LIF dynamics:
/// `v[i] <- v[i] + (input[i] - v[i]) * (dt / tau[i])`.
///
/// On `x86_64` CPUs with AVX2 and FMA, dispatches at runtime to an 8-wide
/// AVX2+FMA kernel with vectorized `tau` validation; on all other targets
/// delegates directly to [`sparsl::simd_leak_integrate`].
pub fn simd_leak_integrate(v: &mut [f32], input: &[f32], tau: &[f32], dt: Tick) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let n = v.len();
            assert_eq!(input.len(), n, "input length must match v");
            assert_eq!(tau.len(), n, "tau length must match v");
            // SAFETY: runtime feature check above confirmed both `avx2` and `fma` are supported.
            let valid = unsafe { avx2::all_tau_valid(tau) };
            if !valid {
                assert_tau_entries(tau);
            }
            let dt_f32 = tick_as_f32(dt);
            // SAFETY: runtime feature check above confirmed `avx2` and `fma`; slices all have length `n`.
            unsafe { avx2::leak_integrate(v, input, tau, dt_f32) };
            return;
        }
    }
    sparsl::simd_leak_integrate(v, input, tau, dt);
}

/// One Euler step of linear sub-threshold LIF dynamics using a pre-validated
/// [`PreparedTau`] reciprocal table:
/// `v[i] <- v[i] + (input[i] - v[i]) * (dt * inv_tau[i])`.
///
/// Eliminates both the per-call `O(N)` `tau` validation pass and per-element
/// floating-point division while matching [`scalar_leak_integrate`] within `1e-6`.
pub fn simd_leak_integrate_prepared(v: &mut [f32], input: &[f32], tau: &PreparedTau, dt: Tick) {
    let n = v.len();
    assert_eq!(input.len(), n, "input length must match v");
    assert_eq!(tau.len(), n, "tau length must match v");
    let dt_f32 = tick_as_f32(dt);
    let inv_tau = tau.inv_tau();

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: runtime feature check above confirmed `avx2` and `fma`; slices all have length `n`.
            unsafe { avx2::leak_integrate_prepared(v, input, inv_tau, dt_f32) };
            return;
        }
    }

    let mut i = 0;
    while i + LANES <= n {
        let mut lane = 0;
        while lane < LANES {
            let idx = i + lane;
            let alpha = dt_f32 * inv_tau[idx];
            v[idx] += (input[idx] - v[idx]) * alpha;
            lane += 1;
        }
        i += LANES;
    }
    while i < n {
        let alpha = dt_f32 * inv_tau[i];
        v[i] += (input[i] - v[i]) * alpha;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32, _mm256_div_ps,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_mul_ps, _mm256_or_si256,
        _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_si256, _mm256_storeu_ps, _mm256_sub_ps,
        _mm256_testz_si256,
    };

    /// Returns `true` iff every entry in `tau` is finite and non-zero.
    ///
    /// # Safety
    ///
    /// Caller must ensure `avx2` is supported on the current CPU.
    #[target_feature(enable = "avx2")]
    // SAFETY: invariant - caller verified AVX2 feature support; all pointer loads stay within `tau.len()`.
    pub(super) unsafe fn all_tau_valid(tau: &[f32]) -> bool {
        let n = tau.len();
        let ptr = tau.as_ptr();
        let abs_mask = _mm256_set1_epi32(0x7fff_ffff_u32 as i32);
        let max_finite = _mm256_set1_epi32(0x7f7f_ffff_u32 as i32);
        let zero = _mm256_setzero_si256();
        let mut any_bad = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` guarantees 8 `f32` (32 bytes) are readable at `ptr.add(i)`.
            let bits = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
            let abs_bits = _mm256_and_si256(bits, abs_mask);
            let is_zero = _mm256_cmpeq_epi32(abs_bits, zero);
            let is_nonfinite = _mm256_cmpgt_epi32(abs_bits, max_finite);
            any_bad = _mm256_or_si256(any_bad, _mm256_or_si256(is_zero, is_nonfinite));
            i += 8;
        }
        if _mm256_testz_si256(any_bad, any_bad) == 0 {
            return false;
        }
        while i < n {
            let t = tau[i];
            if !(t.is_finite() && t != 0.0) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// 8-wide AVX2+FMA leak integration with per-element `dt / tau[i]`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `avx2` and `fma` are supported and `v.len() == input.len() == tau.len()`.
    #[target_feature(enable = "avx2", enable = "fma")]
    // SAFETY: invariant - caller verified AVX2+FMA support and equal slice lengths.
    pub(super) unsafe fn leak_integrate(v: &mut [f32], input: &[f32], tau: &[f32], dt: f32) {
        let n = v.len();
        let v_ptr = v.as_mut_ptr();
        let in_ptr = input.as_ptr();
        let tau_ptr = tau.as_ptr();
        let dt_vec = _mm256_set1_ps(dt);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` and all three slices have length `n`, so each 32-byte load/store is in bounds.
            unsafe {
                let v_vec = _mm256_loadu_ps(v_ptr.add(i));
                let in_vec = _mm256_loadu_ps(in_ptr.add(i));
                let tau_vec = _mm256_loadu_ps(tau_ptr.add(i));
                let alpha = _mm256_div_ps(dt_vec, tau_vec);
                let diff = _mm256_sub_ps(in_vec, v_vec);
                let next = _mm256_fmadd_ps(diff, alpha, v_vec);
                _mm256_storeu_ps(v_ptr.add(i), next);
            }
            i += 8;
        }
        while i < n {
            let alpha = dt / tau[i];
            v[i] += (input[i] - v[i]) * alpha;
            i += 1;
        }
    }

    /// 8-wide AVX2+FMA leak integration using precomputed `inv_tau[i] = 1.0 / tau[i]`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `avx2` and `fma` are supported and `v.len() == input.len() == inv_tau.len()`.
    #[target_feature(enable = "avx2", enable = "fma")]
    // SAFETY: invariant - caller verified AVX2+FMA support and equal slice lengths.
    pub(super) unsafe fn leak_integrate_prepared(
        v: &mut [f32],
        input: &[f32],
        inv_tau: &[f32],
        dt: f32,
    ) {
        let n = v.len();
        let v_ptr = v.as_mut_ptr();
        let in_ptr = input.as_ptr();
        let inv_ptr = inv_tau.as_ptr();
        let dt_vec = _mm256_set1_ps(dt);
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` and all three slices have length `n`, so both 8-lane unaligned loads/stores are in bounds.
            unsafe {
                let v0 = _mm256_loadu_ps(v_ptr.add(i));
                let in0 = _mm256_loadu_ps(in_ptr.add(i));
                let inv0 = _mm256_loadu_ps(inv_ptr.add(i));
                let v1 = _mm256_loadu_ps(v_ptr.add(i + 8));
                let in1 = _mm256_loadu_ps(in_ptr.add(i + 8));
                let inv1 = _mm256_loadu_ps(inv_ptr.add(i + 8));
                let a0 = _mm256_mul_ps(dt_vec, inv0);
                let a1 = _mm256_mul_ps(dt_vec, inv1);
                let d0 = _mm256_sub_ps(in0, v0);
                let d1 = _mm256_sub_ps(in1, v1);
                _mm256_storeu_ps(v_ptr.add(i), _mm256_fmadd_ps(d0, a0, v0));
                _mm256_storeu_ps(v_ptr.add(i + 8), _mm256_fmadd_ps(d1, a1, v1));
            }
            i += 16;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` and all three slices have length `n`.
            unsafe {
                let v_vec = _mm256_loadu_ps(v_ptr.add(i));
                let in_vec = _mm256_loadu_ps(in_ptr.add(i));
                let inv_vec = _mm256_loadu_ps(inv_ptr.add(i));
                let alpha = _mm256_mul_ps(dt_vec, inv_vec);
                let diff = _mm256_sub_ps(in_vec, v_vec);
                let next = _mm256_fmadd_ps(diff, alpha, v_vec);
                _mm256_storeu_ps(v_ptr.add(i), next);
            }
            i += 8;
        }
        while i < n {
            let alpha = dt * inv_tau[i];
            v[i] += (input[i] - v[i]) * alpha;
            i += 1;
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
            let mut v_prepared = v0.clone();
            let mut v_scalar = v0;
            let prepared = PreparedTau::new(&tau);
            simd_leak_integrate(&mut v_simd, &input, &tau, dt);
            simd_leak_integrate_prepared(&mut v_prepared, &input, &prepared, dt);
            scalar_leak_integrate(&mut v_scalar, &input, &tau, dt);
            assert_close(&v_simd, &v_scalar, ATOL);
            assert_close(&v_prepared, &v_scalar, ATOL);
        }
    }

    #[test]
    fn simd_matches_scalar_many_seeds() {
        for seed in 0..32u64 {
            let n = 257;
            let (v0, input, tau, dt) = random_inputs(n, seed ^ 0xB177_C0DE);
            let mut v_simd = v0.clone();
            let mut v_prepared = v0.clone();
            let mut v_scalar = v0;
            let prepared = PreparedTau::new(&tau);
            simd_leak_integrate(&mut v_simd, &input, &tau, dt);
            simd_leak_integrate_prepared(&mut v_prepared, &input, &prepared, dt);
            scalar_leak_integrate(&mut v_scalar, &input, &tau, dt);
            assert_close(&v_simd, &v_scalar, ATOL);
            assert_close(&v_prepared, &v_scalar, ATOL);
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
    fn simd_refuses_tau_inf_in_vector_body() {
        let mut v = [0.0f32; 16];
        let mut tau = [1.0f32; 16];
        tau[9] = f32::INFINITY;
        simd_leak_integrate(&mut v, &[1.0; 16], &tau, 1);
    }

    #[test]
    #[should_panic(expected = "tau[2] must be finite and non-zero")]
    fn prepared_tau_refuses_nan() {
        let _ = PreparedTau::new(&[1.0, 2.0, f32::NAN, 4.0]);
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
