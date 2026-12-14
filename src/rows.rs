//! Row-level kernels: safe, runtime-dispatched wrappers over the per-architecture SIMD
//! primitives in [`crate::simd`], plus portable scalar fallbacks.

#![allow(clippy::needless_range_loop)]

use crate::{ByteOrder, SampleWidth};

/// In-place SIMD forward horizontal differencing for stride-1 little-endian rows (`ELEM_BYTES`
/// in `{1, 2, 4, 8}`) on `aarch64` NEON and `x86_64` AVX2.
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`. On `aarch64`, NEON is
/// mandatory.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64"
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    inline(always)
)]
unsafe fn diff_stride1_simd<const ELEM_BYTES: usize>(row: &mut [u8]) {
    use crate::simd::ops;
    let byte_len = (row.len() / ELEM_BYTES) * ELEM_BYTES;
    let ptr = row.as_mut_ptr();
    // SAFETY: Caller verified target SIMD availability.
    let mut prev = unsafe { ops::zero() };
    let mut i = 0usize;
    while i + 16 <= byte_len {
        // SAFETY: `i + 16 <= byte_len <= row.len()` guarantees 16 readable/writable bytes.
        unsafe {
            let v = ops::load16(ptr.add(i));
            let shifted = ops::alignr_prev::<ELEM_BYTES>(prev, v);
            ops::store16(ptr.add(i), ops::sub_elem::<ELEM_BYTES>(v, shifted));
            prev = v;
        }
        i += 16;
    }
    if i < byte_len {
        let mut pbuf = [0u8; 16];
        if i > 0 {
            // SAFETY: `pbuf` is a 16-byte stack array.
            unsafe { ops::store16(pbuf.as_mut_ptr(), prev) };
        }
        // At most `16 / ELEM_BYTES - 1` samples remain; the `take` bound keeps LLVM from
        // vectorizing this tail with 256-bit ops, whose exit `vzeroupper` costs every row.
        let tail = &mut row[i..byte_len];
        match ELEM_BYTES {
            1 => {
                let mut prev_s = pbuf[15];
                for b in tail.iter_mut().take(15) {
                    let orig = *b;
                    *b = orig.wrapping_sub(prev_s);
                    prev_s = orig;
                }
            }
            2 => {
                let mut prev_s = u16::from_le_bytes([pbuf[14], pbuf[15]]);
                for c in tail.as_chunks_mut::<2>().0.iter_mut().take(7) {
                    let orig = u16::from_le_bytes([c[0], c[1]]);
                    c.copy_from_slice(&orig.wrapping_sub(prev_s).to_le_bytes());
                    prev_s = orig;
                }
            }
            4 => {
                let mut prev_s = u32::from_le_bytes([pbuf[12], pbuf[13], pbuf[14], pbuf[15]]);
                for c in tail.as_chunks_mut::<4>().0.iter_mut().take(3) {
                    let orig = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    c.copy_from_slice(&orig.wrapping_sub(prev_s).to_le_bytes());
                    prev_s = orig;
                }
            }
            8 => {
                let mut prev_s = u64::from_le_bytes([
                    pbuf[8], pbuf[9], pbuf[10], pbuf[11], pbuf[12], pbuf[13], pbuf[14], pbuf[15],
                ]);
                for c in tail.as_chunks_mut::<8>().0.iter_mut().take(1) {
                    let orig = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    c.copy_from_slice(&orig.wrapping_sub(prev_s).to_le_bytes());
                    prev_s = orig;
                }
            }
            _ => unreachable!(),
        }
    }
}

/// In-place NEON forward horizontal differencing for stride-3 interleaved `u8` rows.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory).
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline(always)]
unsafe fn diff_u8_stride3_neon(row: &mut [u8]) {
    use core::arch::aarch64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let mut p0 = unsafe { vdupq_n_u8(0) };
    // SAFETY: as above.
    let mut p1 = unsafe { vdupq_n_u8(0) };
    // SAFETY: as above.
    let mut p2 = unsafe { vdupq_n_u8(0) };
    let mut i = 0usize;
    while i + 48 <= len {
        // SAFETY: `i + 48 <= len` guarantees 48 readable/writable bytes at `ptr.add(i)`.
        unsafe {
            let mut v = vld3q_u8(ptr.add(i));
            let s0 = vextq_u8::<15>(p0, v.0);
            let s1 = vextq_u8::<15>(p1, v.1);
            let s2 = vextq_u8::<15>(p2, v.2);
            p0 = v.0;
            p1 = v.1;
            p2 = v.2;
            v.0 = vsubq_u8(v.0, s0);
            v.1 = vsubq_u8(v.1, s1);
            v.2 = vsubq_u8(v.2, s2);
            vst3q_u8(ptr.add(i), v);
        }
        i += 48;
    }
    if i < len {
        let mut prev = if i >= 3 {
            // SAFETY: NEON is mandatory on `aarch64`; pure register lane extract intrinsics.
            unsafe {
                [
                    vgetq_lane_u8::<15>(p0),
                    vgetq_lane_u8::<15>(p1),
                    vgetq_lane_u8::<15>(p2),
                ]
            }
        } else {
            [0u8; 3]
        };
        let mut idx = i;
        while idx + 3 <= len {
            for c in 0..3 {
                let orig = row[idx + c];
                row[idx + c] = orig.wrapping_sub(prev[c]);
                prev[c] = orig;
            }
            idx += 3;
        }
    }
}

/// In-place AVX2/SSSE3 forward horizontal differencing for stride-3 `u8` rows.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_u8_stride3_avx2(row: &mut [u8]) {
    use core::arch::x86_64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let mut prev = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable/writable bytes at `ptr.add(i)`.
        let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let shifted = _mm_alignr_epi8::<13>(v, prev);
        // SAFETY: same 16 bytes at `ptr.add(i)` as the load above; the store is unaligned.
        unsafe { _mm_storeu_si128(ptr.add(i) as *mut __m128i, _mm_sub_epi8(v, shifted)) };
        prev = v;
        i += 16;
    }
    if i < len {
        let mut tail_prev = [0u8; 3];
        if i >= 3 {
            let mut pbuf = [0u8; 16];
            // SAFETY: `pbuf` is a 16-byte stack array.
            unsafe { _mm_storeu_si128(pbuf.as_mut_ptr() as *mut __m128i, prev) };
            tail_prev.copy_from_slice(&pbuf[13..16]);
        }
        let mut idx = i;
        while idx < len {
            let lane = (idx - i) % 3;
            let orig = row[idx];
            row[idx] = orig.wrapping_sub(tail_prev[lane]);
            tail_prev[lane] = orig;
            idx += 1;
        }
    }
}

/// In-place SIMD forward horizontal differencing for stride-4 interleaved `u8` rows (RGBA / 4-band)
/// on `aarch64` NEON and `x86_64` AVX2.
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`. On `aarch64`, NEON is
/// mandatory.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64"
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    inline(always)
)]
unsafe fn diff_u8_stride4_simd(row: &mut [u8]) {
    use crate::simd::ops;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: Caller verified target SIMD availability.
    let mut prev = unsafe { ops::zero() };
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable/writable bytes at `ptr.add(i)`.
        unsafe {
            let v = ops::load16(ptr.add(i));
            let shifted = ops::alignr_prev::<4>(prev, v);
            ops::store16(ptr.add(i), ops::sub_elem::<1>(v, shifted));
            prev = v;
        }
        i += 16;
    }
    if i < len {
        let mut tail_prev = [0u8; 4];
        if i >= 4 {
            let mut pbuf = [0u8; 16];
            // SAFETY: `pbuf` is a 16-byte stack array.
            unsafe { ops::store16(pbuf.as_mut_ptr(), prev) };
            tail_prev.copy_from_slice(&pbuf[12..16]);
        }
        let mut idx = i;
        while idx < len {
            let lane = (idx - i) & 3;
            let orig = row[idx];
            row[idx] = orig.wrapping_sub(tail_prev[lane]);
            tail_prev[lane] = orig;
            idx += 1;
        }
    }
}

// ============================================================================

/// Portable SIMD 16-lane Kogge-Stone prefix sum for stride-1 byte streams.
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
pub(crate) unsafe fn prefix_sum_stride1_simd(row: &mut [u8]) {
    use crate::simd::decode;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: Caller guarantees target SIMD availability.
    let mut carry = unsafe { decode::carry1_zero() };
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable/writable bytes at `ptr.add(i)`.
        unsafe { decode::prefix_sum_u8_stride1_16(ptr.add(i), &mut carry) };
        i += 16;
    }

    if i < len {
        let mut acc = if i > 0 { row[i - 1] } else { 0 };
        for b in &mut row[i..] {
            acc = acc.wrapping_add(*b);
            *b = acc;
        }
    }
}

/// Portable SIMD Kogge-Stone prefix sum for stride-3 interleaved byte streams
/// (48-byte `vld3q_u8`/`vst3q_u8` on NEON; 16-byte load / 12-byte commit on AVX2 & WASM `simd128`).
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
pub(crate) unsafe fn prefix_sum_stride3_simd(row: &mut [u8]) {
    use crate::simd::decode;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: Caller guarantees target SIMD availability.
    let mut carry = unsafe { decode::carry3_zero() };
    let mut i = 0usize;

    while i + decode::STRIDE3_READ_BYTES <= len {
        // SAFETY: `i + STRIDE3_READ_BYTES <= len` guarantees readable/writable chunk bytes at `ptr.add(i)`.
        unsafe { decode::prefix_sum_u8_stride3_chunk(ptr.add(i), &mut carry) };
        i += decode::STRIDE3_ADVANCE_BYTES;
    }

    if i < len {
        let mut idx = i.max(3);
        while idx < len {
            row[idx] = row[idx].wrapping_add(row[idx - 3]);
            idx += 1;
        }
    }
}

/// Portable SIMD 16-byte Kogge-Stone prefix sum for stride-4 interleaved byte streams (RGBA / 4-band).
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
pub(crate) unsafe fn prefix_sum_stride4_simd(row: &mut [u8]) {
    use crate::simd::decode;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: Caller guarantees target SIMD availability.
    let mut carry = unsafe { decode::carry1_zero() };
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable/writable bytes at `ptr.add(i)`.
        unsafe { decode::prefix_sum_u8_stride4_16(ptr.add(i), &mut carry) };
        i += 16;
    }

    if i < len {
        let mut idx = i.max(4);
        while idx < len {
            row[idx] = row[idx].wrapping_add(row[idx - 4]);
            idx += 1;
        }
    }
}

#[inline(always)]
pub(crate) fn prefix_sum_scalar(row: &mut [u8], stride: usize) {
    if stride == 1 {
        let mut acc = 0u8;
        for b in row.iter_mut() {
            acc = acc.wrapping_add(*b);
            *b = acc;
        }
    } else if stride == 3 {
        let mut a0 = 0u8;
        let mut a1 = 0u8;
        let mut a2 = 0u8;
        let mut i = 0usize;
        let len = row.len();
        while i + 3 <= len {
            a0 = a0.wrapping_add(row[i]);
            row[i] = a0;
            a1 = a1.wrapping_add(row[i + 1]);
            row[i + 1] = a1;
            a2 = a2.wrapping_add(row[i + 2]);
            row[i + 2] = a2;
            i += 3;
        }
        while i < len {
            row[i] = row[i].wrapping_add(row[i - 3]);
            i += 1;
        }
    } else {
        for i in stride..row.len() {
            row[i] = row[i].wrapping_add(row[i - stride]);
        }
    }
}

pub(crate) fn diff_bytes_from(src: &[u8], dst: &mut [u8], stride: usize, simd: Option<SimdToken>) {
    let len = src.len();
    debug_assert_eq!(len, dst.len());
    let head = stride.min(len);
    dst[..head].copy_from_slice(&src[..head]);
    let mut i = head;
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if simd.is_some() {
        use core::arch::aarch64::*;
        while i + 16 <= len {
            // SAFETY: NEON is mandatory on `aarch64`; `i >= stride` and `i + 16 <= len == dst.len()`
            // guarantee 16 readable bytes at `src.as_ptr().add(i)` and `src.as_ptr().add(i - stride)`
            // and 16 writable bytes at `dst.as_mut_ptr().add(i)`.
            unsafe {
                let a = vld1q_u8(src.as_ptr().add(i));
                let b = vld1q_u8(src.as_ptr().add(i - stride));
                vst1q_u8(dst.as_mut_ptr().add(i), vsubq_u8(a, b));
            }
            i += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if simd.is_some() {
        // SAFETY: the `SimdToken` proves AVX2; `*i >= stride` and `src.len() == dst.len()`.
        unsafe { diff_bytes_from_avx2_tail(src, dst, stride, &mut i) };
    }
    let _ = simd;
    while i < len {
        dst[i] = src[i].wrapping_sub(src[i - stride]);
        i += 1;
    }
}

/// AVX2 32-byte horizontal byte differencing loop `dst[i] = src[i] - src[i - stride]`.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`, ensure `src.len() == dst.len()`,
/// and ensure `*i >= stride`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_bytes_from_avx2_tail(src: &[u8], dst: &mut [u8], stride: usize, i: &mut usize) {
    use core::arch::x86_64::*;
    let len = src.len();
    while *i + 32 <= len {
        // SAFETY: `*i + 32 <= len` guarantees 32 readable bytes at `src.as_ptr().add(*i)`.
        let a = unsafe { _mm256_loadu_si256(src.as_ptr().add(*i) as *const __m256i) };
        // SAFETY: `*i >= stride` and `*i + 32 <= len` guarantee 32 readable bytes at `src.as_ptr().add(*i - stride)`.
        let b = unsafe { _mm256_loadu_si256(src.as_ptr().add(*i - stride) as *const __m256i) };
        // SAFETY: `*i + 32 <= len == dst.len()` guarantees 32 writable bytes at `dst.as_mut_ptr().add(*i)`.
        unsafe {
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(*i) as *mut __m256i,
                _mm256_sub_epi8(a, b),
            );
        }
        *i += 32;
    }
}

// ============================================================================
// Runtime SIMD availability
// ============================================================================

/// Zero-sized proof that this target's vector kernels may be called.
///
/// The only way to obtain one is [`SimdToken::detect`], which succeeds exactly when the
/// required instruction set is present (AVX2 on `x86_64`, NEON on `aarch64`, `simd128` on
/// `wasm32`) and the scalar-only override is not set. Every `unsafe` kernel call that needs
/// that feature is gated on holding a token, so the check cannot be forgotten or faked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SimdToken(());

impl SimdToken {
    /// Detect vector support; `None` means only scalar paths may run.
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        simd_detected().then_some(Self(()))
    }
}

/// Whether the vector kernels for this target may be called.
///
/// `x86_64` requires AVX2: detected at runtime with the `std` feature, otherwise only when
/// compiled with `-C target-feature=+avx2`. NEON is mandatory on `aarch64`; WASM requires the
/// `simd128` target feature at compile time. Everything else is scalar-only.
///
/// Building with `RUSTFLAGS="--cfg deltiff_force_scalar"` forces the scalar paths on
/// every target (used for scalar-control CI runs and Miri).
#[cfg(all(target_arch = "x86_64", not(deltiff_force_scalar)))]
#[inline]
fn simd_detected() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx2")
    }
}

#[cfg(all(
    any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    not(deltiff_force_scalar)
))]
#[inline]
fn simd_detected() -> bool {
    true
}

#[cfg(any(
    deltiff_force_scalar,
    not(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
#[inline]
fn simd_detected() -> bool {
    false
}

// ============================================================================
// Fixed-width words with explicit byte order (scalar paths)
// ============================================================================

pub(crate) trait Word<const B: usize>: Copy {
    fn load(bytes: [u8; B], bo: ByteOrder) -> Self;
    fn store(self, bo: ByteOrder) -> [u8; B];
    fn wadd(self, rhs: Self) -> Self;
    fn wsub(self, rhs: Self) -> Self;
}

macro_rules! impl_word {
    ($($t:ty : $b:literal),+ $(,)?) => {
        $(
            impl Word<$b> for $t {
                #[inline(always)]
                fn load(bytes: [u8; $b], bo: ByteOrder) -> Self {
                    match bo {
                        ByteOrder::Little => <$t>::from_le_bytes(bytes),
                        ByteOrder::Big => <$t>::from_be_bytes(bytes),
                    }
                }
                #[inline(always)]
                fn store(self, bo: ByteOrder) -> [u8; $b] {
                    match bo {
                        ByteOrder::Little => self.to_le_bytes(),
                        ByteOrder::Big => self.to_be_bytes(),
                    }
                }
                #[inline(always)]
                fn wadd(self, rhs: Self) -> Self { self.wrapping_add(rhs) }
                #[inline(always)]
                fn wsub(self, rhs: Self) -> Self { self.wrapping_sub(rhs) }
            }
        )+
    };
}

impl_word!(u8: 1, u16: 2, u32: 4, u64: 8, u128: 16);

/// Scalar forward differencing `row[i] -= row[i - stride]` over `B`-byte words.
#[inline(always)]
pub(crate) fn diff_words<T: Word<B>, const B: usize>(row: &mut [u8], stride: usize, bo: ByteOrder) {
    let (chunks, _) = row.as_chunks_mut::<B>();
    for i in (stride..chunks.len()).rev() {
        let a = T::load(chunks[i], bo);
        let b = T::load(chunks[i - stride], bo);
        chunks[i] = a.wsub(b).store(bo);
    }
}

/// Const-stride prefix sum keeping the `N` running per-channel sums in registers.
///
/// Trailing samples (when the word count is not a multiple of `N`) continue the first
/// `remainder` running sums, matching `row[i] += row[i - N]` exactly.
#[inline(always)]
fn prefix_sum_words_const<T: Word<B>, const B: usize, const N: usize>(
    row: &mut [u8],
    bo: ByteOrder,
) {
    let (chunks, _) = row.as_chunks_mut::<B>();
    let zero = T::load([0u8; B], bo);
    let mut acc = [zero; N];
    let (groups, rest) = chunks.as_chunks_mut::<N>();
    for group in groups {
        for (slot, word) in acc.iter_mut().zip(group.iter_mut()) {
            *slot = slot.wadd(T::load(*word, bo));
            *word = slot.store(bo);
        }
    }
    for (slot, word) in acc.iter_mut().zip(rest.iter_mut()) {
        *slot = slot.wadd(T::load(*word, bo));
        *word = slot.store(bo);
    }
}

/// Scalar inverse differencing (prefix sum) `row[i] += row[i - stride]` over `B`-byte words.
///
/// Strides 1-4 use const-stride loops with register-resident running sums.
#[inline(always)]
pub(crate) fn prefix_sum_words<T: Word<B>, const B: usize>(
    row: &mut [u8],
    stride: usize,
    bo: ByteOrder,
) {
    match stride {
        1 => prefix_sum_words_const::<T, B, 1>(row, bo),
        2 => prefix_sum_words_const::<T, B, 2>(row, bo),
        3 => prefix_sum_words_const::<T, B, 3>(row, bo),
        4 => prefix_sum_words_const::<T, B, 4>(row, bo),
        _ => prefix_sum_words_generic::<T, B>(row, stride, bo),
    }
}

/// Reference scalar prefix sum for arbitrary strides.
#[inline(always)]
pub(crate) fn prefix_sum_words_generic<T: Word<B>, const B: usize>(
    row: &mut [u8],
    stride: usize,
    bo: ByteOrder,
) {
    let (chunks, _) = row.as_chunks_mut::<B>();
    for i in stride..chunks.len() {
        let a = T::load(chunks[i], bo);
        let b = T::load(chunks[i - stride], bo);
        chunks[i] = a.wadd(b).store(bo);
    }
}

// ============================================================================
// Predictor 2: wide little-endian stride-1 prefix sums (SIMD)
// ============================================================================

/// SIMD 8-lane `u16` little-endian horizontal prefix sum, in place, over `row.len() / 2` samples.
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn prefix_sum_u16_le_simd(row: &mut [u8]) {
    use crate::simd::decode;
    let n = row.len() / 2;
    let ptr = row.as_mut_ptr();
    // SAFETY: Caller guarantees target SIMD availability.
    let mut carry = unsafe { decode::p2_u16_carry_zero() };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 16 readable/writable bytes at `ptr.add(i * 2)`; the
        // kernel loads the whole vector before storing it back.
        unsafe { decode::p2_u16_step_8(ptr.add(i * 2), ptr.add(i * 2), &mut carry) };
        i += 8;
    }
    let mut acc: u16 = if i > 0 {
        u16::from_le_bytes([row[(i - 1) * 2], row[(i - 1) * 2 + 1]])
    } else {
        0
    };
    while i < n {
        acc = acc.wrapping_add(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]));
        row[i * 2..i * 2 + 2].copy_from_slice(&acc.to_le_bytes());
        i += 1;
    }
}

/// SIMD `u32` little-endian horizontal prefix sum (NEON/WASM 4-wide, AVX2 8-wide), in place.
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn prefix_sum_u32_le_simd(row: &mut [u8]) {
    use crate::simd::decode;
    let n = row.len() / 4;
    let ptr = row.as_mut_ptr();
    // SAFETY: Caller guarantees target SIMD availability.
    let mut carry = unsafe { decode::p2_f32_carry_zero() };
    let mut i = 0usize;
    while i + decode::P2_F32_LANES <= n {
        // SAFETY: `i + P2_F32_LANES <= n` guarantees `P2_F32_LANES * 4` readable/writable bytes.
        unsafe { decode::p2_f32_step_chunk(ptr.add(i * 4), ptr.add(i * 4), &mut carry) };
        i += decode::P2_F32_LANES;
    }
    if i < n {
        // SAFETY: Caller guarantees target SIMD availability; carry holds the last running sum.
        let mut acc = unsafe { decode::p2_f32_carry_scalar(carry) };
        while i < n {
            let off = i * 4;
            acc = acc.wrapping_add(u32::from_le_bytes([
                row[off],
                row[off + 1],
                row[off + 2],
                row[off + 3],
            ]));
            row[off..off + 4].copy_from_slice(&acc.to_le_bytes());
            i += 1;
        }
    }
}

#[inline]
pub(crate) fn prefix_sum_stride1(row: &mut [u8], simd: Option<SimdToken>) {
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if let Some(_simd) = simd {
        // SAFETY: a `SimdToken` exists only when AVX2 (x86_64) / NEON / simd128 is available; the
        // kernel bounds all accesses to `row.len()`.
        unsafe { prefix_sum_stride1_simd(row) };
        return;
    }
    let _ = simd;
    prefix_sum_scalar(row, 1);
}

#[inline]
pub(crate) fn prefix_sum_stride3(row: &mut [u8], simd: Option<SimdToken>) {
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if let Some(_simd) = simd {
        // SAFETY: see `prefix_sum_stride1`.
        unsafe { prefix_sum_stride3_simd(row) };
        return;
    }
    let _ = simd;
    prefix_sum_scalar(row, 3);
}

#[inline]
pub(crate) fn prefix_sum_stride4(row: &mut [u8], simd: Option<SimdToken>) {
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if let Some(_simd) = simd {
        // SAFETY: see `prefix_sum_stride1`.
        unsafe { prefix_sum_stride4_simd(row) };
        return;
    }
    let _ = simd;
    prefix_sum_scalar(row, 4);
}

/// Inverse Predictor 2 over one scanline of `bps`-wide samples with `spp` interleaved samples.
pub(crate) fn decode_row_p2(
    row: &mut [u8],
    spp: usize,
    bps: SampleWidth,
    bo: ByteOrder,
    simd: Option<SimdToken>,
) {
    #[cfg_attr(
        not(any(
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ),
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )),
        allow(unused_variables)
    )]
    let wide_simd = simd.filter(|_| spp == 1 && bo == ByteOrder::Little);
    match bps {
        SampleWidth::One => match spp {
            1 => prefix_sum_stride1(row, simd),
            3 => prefix_sum_stride3(row, simd),
            4 => prefix_sum_stride4(row, simd),
            s => prefix_sum_scalar(row, s),
        },
        SampleWidth::Two => {
            #[cfg(any(
                all(
                    target_arch = "aarch64",
                    target_feature = "neon",
                    target_endian = "little"
                ),
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            if wide_simd.is_some() {
                // SAFETY: the `SimdToken` proves SIMD availability.
                unsafe { prefix_sum_u16_le_simd(row) };
                return;
            }
            prefix_sum_words::<u16, 2>(row, spp, bo);
        }
        SampleWidth::Four => {
            #[cfg(any(
                all(
                    target_arch = "aarch64",
                    target_feature = "neon",
                    target_endian = "little"
                ),
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            if wide_simd.is_some() {
                // SAFETY: the `SimdToken` proves SIMD availability.
                unsafe { prefix_sum_u32_le_simd(row) };
                return;
            }
            prefix_sum_words::<u32, 4>(row, spp, bo);
        }
        SampleWidth::Eight => prefix_sum_words::<u64, 8>(row, spp, bo),
        SampleWidth::Sixteen => prefix_sum_words::<u128, 16>(row, spp, bo),
    }
}

// ============================================================================
// Predictor 2 forward (encode) row dispatch
// ============================================================================

#[inline(always)]
fn diff_stride1_dispatch<T: Word<B>, const B: usize>(row: &mut [u8], simd: Option<SimdToken>) {
    const { assert!(B == 1 || B == 2 || B == 4 || B == 8) };
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        target_arch = "x86_64"
    ))]
    if let Some(_simd) = simd {
        // SAFETY: `simd` is held only when AVX2 (x86_64) / NEON (aarch64) is available.
        unsafe { diff_stride1_simd::<B>(row) };
        return;
    }
    let _ = simd;
    diff_words::<T, B>(row, 1, ByteOrder::Little);
}

/// Forward Predictor 2 over one scanline.
pub(crate) fn encode_row_p2(
    row: &mut [u8],
    spp: usize,
    bps: SampleWidth,
    bo: ByteOrder,
    simd: Option<SimdToken>,
) {
    let le_simd = simd.filter(|_| bo == ByteOrder::Little);
    match (bps, spp) {
        (SampleWidth::One, 1) => diff_stride1_dispatch::<u8, 1>(row, simd),
        (SampleWidth::One, 3) => {
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ))]
            if let Some(_simd) = simd {
                // SAFETY: NEON is mandatory on `aarch64`.
                unsafe { diff_u8_stride3_neon(row) };
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(_simd) = simd {
                // SAFETY: the `SimdToken` proves AVX2.
                unsafe { diff_u8_stride3_avx2(row) };
                return;
            }
            diff_words::<u8, 1>(row, 3, bo);
        }
        (SampleWidth::One, 4) => {
            #[cfg(any(
                all(
                    target_arch = "aarch64",
                    target_feature = "neon",
                    target_endian = "little"
                ),
                target_arch = "x86_64"
            ))]
            if let Some(_simd) = simd {
                // SAFETY: the `SimdToken` proves NEON (`aarch64`) / AVX2 (`x86_64`).
                unsafe { diff_u8_stride4_simd(row) };
                return;
            }
            diff_words::<u8, 1>(row, 4, bo);
        }
        (SampleWidth::One, s) => diff_words::<u8, 1>(row, s, bo),
        (SampleWidth::Two, 1) if le_simd.is_some() => diff_stride1_dispatch::<u16, 2>(row, le_simd),
        (SampleWidth::Four, 1) if le_simd.is_some() => {
            diff_stride1_dispatch::<u32, 4>(row, le_simd)
        }
        (SampleWidth::Eight, 1) if le_simd.is_some() => {
            diff_stride1_dispatch::<u64, 8>(row, le_simd)
        }
        (SampleWidth::Two, s) => diff_words::<u16, 2>(row, s, bo),
        (SampleWidth::Four, s) => diff_words::<u32, 4>(row, s, bo),
        (SampleWidth::Eight, s) => diff_words::<u64, 8>(row, s, bo),
        (SampleWidth::Sixteen, s) => diff_words::<u128, 16>(row, s, bo),
    }
}

// ============================================================================
// Predictor 3: byte-plane unshuffle (decode) rows
// ============================================================================

/// SIMD 4-plane (MSB-first) -> `f32` transpose for one band. Returns how many leading samples
/// were processed (a multiple of the vector chunk).
///
/// # Safety
/// On `x86_64`, caller must verify AVX2. `p0..p3` must each have `>= dst.len()` bytes.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn unshuffle_f32_stride1_simd(planes: [&[u8]; 4], dst: &mut [f32]) -> usize {
    use crate::simd::decode;
    let [p0, p1, p2, p3] = planes;
    let n = dst.len();
    let mut i = 0usize;
    while i + decode::P3_STRIDE1_LANES <= n {
        // SAFETY: `i + P3_STRIDE1_LANES <= n == dst.len()` and caller guarantees each plane has
        // at least `n` bytes.
        unsafe {
            decode::p3_unshuffle_stride1_chunk(
                [
                    p0.as_ptr().add(i),
                    p1.as_ptr().add(i),
                    p2.as_ptr().add(i),
                    p3.as_ptr().add(i),
                ],
                dst.as_mut_ptr().add(i),
            );
        }
        i += decode::P3_STRIDE1_LANES;
    }
    i
}

/// Unshuffle one scanline of single-band `f32` planes (MSB-first) into `dst` (`dst.len()` samples).
pub(crate) fn unshuffle_row_f32_stride1(
    planes: [&[u8]; 4],
    dst: &mut [f32],
    simd: Option<SimdToken>,
) {
    let n = dst.len();
    let [p0, p1, p2, p3] = planes;
    assert!(p0.len() >= n && p1.len() >= n && p2.len() >= n && p3.len() >= n);
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if let Some(_simd) = simd {
        // SAFETY: the `SimdToken` proves SIMD availability; plane lengths asserted above.
        i = unsafe { unshuffle_f32_stride1_simd([p0, p1, p2, p3], dst) };
    }
    let _ = simd;
    while i < n {
        dst[i] = f32::from_le_bytes([p3[i], p2[i], p1[i], p0[i]]);
        i += 1;
    }
}

/// SIMD 3-band chunky 4-plane -> three planar `f32` rows (16 pixels per iteration). Returns
/// how many leading pixels were processed.
///
/// # Safety
/// On `x86_64`, caller must verify AVX2. `p0..p3` must each have `>= dst0.len() * 3` bytes and
/// `dst1`/`dst2` must be at least `dst0.len()` long.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64"
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn unshuffle_f32_stride3_simd(planes: [&[u8]; 4], dst: [&mut [f32]; 3]) -> usize {
    use crate::simd::decode;
    let [p0, p1, p2, p3] = planes;
    let [dst0, dst1, dst2] = dst;
    let w = dst0.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let byte_off = x * 3;
        // SAFETY: `x + 16 <= w` guarantees `byte_off + 48 <= w * 3 <= p*.len()` and 16 writable
        // `f32`s in each destination row.
        unsafe {
            decode::p3_unshuffle_stride3_16(
                [
                    p0.as_ptr().add(byte_off),
                    p1.as_ptr().add(byte_off),
                    p2.as_ptr().add(byte_off),
                    p3.as_ptr().add(byte_off),
                ],
                [
                    dst0.as_mut_ptr().add(x),
                    dst1.as_mut_ptr().add(x),
                    dst2.as_mut_ptr().add(x),
                ],
            );
        }
        x += 16;
    }
    x
}

/// Unshuffle one scanline of 3-band chunky `f32` planes (MSB-first) into three planar rows.
pub(crate) fn unshuffle_row_f32_stride3(
    planes: [&[u8]; 4],
    dst: [&mut [f32]; 3],
    simd: Option<SimdToken>,
) {
    let [p0, p1, p2, p3] = planes;
    let [d0, d1, d2] = dst;
    let w = d0.len();
    assert!(d1.len() >= w && d2.len() >= w);
    assert!(p0.len() >= w * 3 && p1.len() >= w * 3 && p2.len() >= w * 3 && p3.len() >= w * 3);
    #[allow(unused_mut)]
    let mut x = 0usize;
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        target_arch = "x86_64"
    ))]
    if let Some(_simd) = simd {
        // SAFETY: the `SimdToken` proves SIMD availability; lengths asserted above.
        x = unsafe { unshuffle_f32_stride3_simd([p0, p1, p2, p3], [&mut *d0, &mut *d1, &mut *d2]) };
    }
    let _ = simd;
    while x < w {
        let base = x * 3;
        d0[x] = f32::from_le_bytes([p3[base], p2[base], p1[base], p0[base]]);
        d1[x] = f32::from_le_bytes([p3[base + 1], p2[base + 1], p1[base + 1], p0[base + 1]]);
        d2[x] = f32::from_le_bytes([p3[base + 2], p2[base + 2], p1[base + 2], p0[base + 2]]);
        x += 1;
    }
}

/// SIMD 4-band chunky 4-plane -> four planar `f32` rows (16 pixels per iteration on NEON).
/// Returns how many leading pixels were processed.
///
/// # Safety
/// `p0..p3` must each have `>= dst[0].len() * 4` bytes and `dst[1..4]` must be at least
/// `dst[0].len()` long.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline(always)]
unsafe fn unshuffle_f32_stride4_simd(planes: [&[u8]; 4], dst: [&mut [f32]; 4]) -> usize {
    use crate::simd::decode;
    let [p0, p1, p2, p3] = planes;
    let [dst0, dst1, dst2, dst3] = dst;
    let w = dst0.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let byte_off = x * 4;
        // SAFETY: `x + 16 <= w` guarantees `byte_off + 64 <= w * 4 <= p*.len()` and 16 writable
        // `f32`s in each destination row.
        unsafe {
            decode::p3_unshuffle_stride4_16(
                [
                    p0.as_ptr().add(byte_off),
                    p1.as_ptr().add(byte_off),
                    p2.as_ptr().add(byte_off),
                    p3.as_ptr().add(byte_off),
                ],
                [
                    dst0.as_mut_ptr().add(x),
                    dst1.as_mut_ptr().add(x),
                    dst2.as_mut_ptr().add(x),
                    dst3.as_mut_ptr().add(x),
                ],
            );
        }
        x += 16;
    }
    x
}

/// Unshuffle one scanline of 4-band chunky `f32` planes (MSB-first) into four planar rows.
pub(crate) fn unshuffle_row_f32_stride4(
    planes: [&[u8]; 4],
    dst: [&mut [f32]; 4],
    simd: Option<SimdToken>,
) {
    let [p0, p1, p2, p3] = planes;
    let [d0, d1, d2, d3] = dst;
    let w = d0.len();
    assert!(d1.len() >= w && d2.len() >= w && d3.len() >= w);
    assert!(p0.len() >= w * 4 && p1.len() >= w * 4 && p2.len() >= w * 4 && p3.len() >= w * 4);
    #[allow(unused_mut)]
    let mut x = 0usize;
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if let Some(_simd) = simd {
        // SAFETY: the `SimdToken` proves NEON availability; lengths asserted above.
        x = unsafe {
            unshuffle_f32_stride4_simd([p0, p1, p2, p3], [&mut *d0, &mut *d1, &mut *d2, &mut *d3])
        };
    }
    let _ = simd;
    while x < w {
        let base = x * 4;
        d0[x] = f32::from_le_bytes([p3[base], p2[base], p1[base], p0[base]]);
        d1[x] = f32::from_le_bytes([p3[base + 1], p2[base + 1], p1[base + 1], p0[base + 1]]);
        d2[x] = f32::from_le_bytes([p3[base + 2], p2[base + 2], p1[base + 2], p0[base + 2]]);
        d3[x] = f32::from_le_bytes([p3[base + 3], p2[base + 3], p1[base + 3], p0[base + 3]]);
        x += 1;
    }
}

/// SIMD 2-plane (MSB-first) -> `u16` (binary16) transpose for one band.
///
/// # Safety
/// On `x86_64`, caller must verify AVX2. `p0`, `p1` must each have `>= dst.len()` bytes.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn unshuffle_u16_stride1_simd(planes: [&[u8]; 2], dst: &mut [u16]) -> usize {
    use crate::simd::decode;
    let [p0, p1] = planes;
    let n = dst.len();
    let mut i = 0usize;
    while i + decode::P3_U16_STRIDE1_LANES <= n {
        // SAFETY: `i + P3_U16_STRIDE1_LANES <= n == dst.len()` and caller guarantees each plane
        // has at least `n` bytes.
        unsafe {
            decode::p3_unshuffle_u16_stride1_chunk(
                [p0.as_ptr().add(i), p1.as_ptr().add(i)],
                dst.as_mut_ptr().add(i),
            );
        }
        i += decode::P3_U16_STRIDE1_LANES;
    }
    i
}

/// Unshuffle one scanline of single-band `u16` (binary16) planes (MSB-first) into `dst`.
pub(crate) fn unshuffle_row_u16_stride1(
    planes: [&[u8]; 2],
    dst: &mut [u16],
    simd: Option<SimdToken>,
) {
    let n = dst.len();
    let [p0, p1] = planes;
    assert!(p0.len() >= n && p1.len() >= n);
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if let Some(_simd) = simd {
        // SAFETY: the `SimdToken` proves SIMD availability; plane lengths asserted above.
        i = unsafe { unshuffle_u16_stride1_simd([p0, p1], dst) };
    }
    let _ = simd;
    while i < n {
        dst[i] = u16::from_le_bytes([p1[i], p0[i]]);
        i += 1;
    }
}

/// SIMD 8-plane (MSB-first) -> `f64` transpose for one band.
///
/// # Safety
/// On `x86_64`, caller must verify AVX2. Each plane in `planes` must have `>= dst.len()` bytes.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn unshuffle_f64_stride1_simd(planes: [&[u8]; 8], dst: &mut [f64]) -> usize {
    use crate::simd::decode;
    let n = dst.len();
    let mut i = 0usize;
    while i + decode::P3_F64_STRIDE1_LANES <= n {
        // SAFETY: `i + P3_F64_STRIDE1_LANES <= n == dst.len()` and caller guarantees each plane
        // has at least `n` bytes.
        unsafe {
            decode::p3_unshuffle_f64_stride1_chunk(
                [
                    planes[0].as_ptr().add(i),
                    planes[1].as_ptr().add(i),
                    planes[2].as_ptr().add(i),
                    planes[3].as_ptr().add(i),
                    planes[4].as_ptr().add(i),
                    planes[5].as_ptr().add(i),
                    planes[6].as_ptr().add(i),
                    planes[7].as_ptr().add(i),
                ],
                dst.as_mut_ptr().add(i),
            );
        }
        i += decode::P3_F64_STRIDE1_LANES;
    }
    i
}

/// Unshuffle one scanline of single-band `f64` planes (MSB-first) into `dst`.
pub(crate) fn unshuffle_row_f64_stride1(
    planes: [&[u8]; 8],
    dst: &mut [f64],
    simd: Option<SimdToken>,
) {
    let n = dst.len();
    for p in &planes {
        assert!(p.len() >= n);
    }
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if let Some(_simd) = simd {
        // SAFETY: the `SimdToken` proves SIMD availability; plane lengths asserted above.
        i = unsafe { unshuffle_f64_stride1_simd(planes, dst) };
    }
    let _ = simd;
    while i < n {
        dst[i] = f64::from_le_bytes([
            planes[7][i],
            planes[6][i],
            planes[5][i],
            planes[4][i],
            planes[3][i],
            planes[2][i],
            planes[1][i],
            planes[0][i],
        ]);
        i += 1;
    }
}

// ============================================================================
// Byte-plane shuffle (4-plane SIMD transpose)
// ============================================================================

/// AVX2/SSSE3 4-plane byte transpose: for each 4-byte element of `src`, byte 3 is written to
/// `out[0]`, byte 2 to `out[1]`, byte 1 to `out[2]`, byte 0 to `out[3]`. Returns the number of
/// leading elements processed (a multiple of 16).
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`, `src.len() >= n * 4`, and that each
/// `out[k]` points to `>= n` writable bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shuffle4_msb_first_simd(src: &[u8], out: [*mut u8; 4], n: usize) -> usize {
    use core::arch::x86_64::*;
    let sptr = src.as_ptr();
    let shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and `src.len() >= n * 4` guarantee 64 readable bytes.
        let (r0, r1, r2, r3) = unsafe {
            (
                _mm_loadu_si128(sptr.add(i * 4) as *const __m128i),
                _mm_loadu_si128(sptr.add(i * 4 + 16) as *const __m128i),
                _mm_loadu_si128(sptr.add(i * 4 + 32) as *const __m128i),
                _mm_loadu_si128(sptr.add(i * 4 + 48) as *const __m128i),
            )
        };
        let a0 = _mm_shuffle_epi8(r0, shuf);
        let a1 = _mm_shuffle_epi8(r1, shuf);
        let a2 = _mm_shuffle_epi8(r2, shuf);
        let a3 = _mm_shuffle_epi8(r3, shuf);

        let lo01 = _mm_unpacklo_epi32(a0, a1);
        let lo23 = _mm_unpacklo_epi32(a2, a3);
        let hi01 = _mm_unpackhi_epi32(a0, a1);
        let hi23 = _mm_unpackhi_epi32(a2, a3);

        let byte0 = _mm_unpacklo_epi64(lo01, lo23);
        let byte1 = _mm_unpackhi_epi64(lo01, lo23);
        let byte2 = _mm_unpacklo_epi64(hi01, hi23);
        let byte3 = _mm_unpackhi_epi64(hi01, hi23);

        // SAFETY: `i + 16 <= n` guarantees 16 writable bytes in each output plane.
        unsafe {
            _mm_storeu_si128(out[0].add(i) as *mut __m128i, byte3);
            _mm_storeu_si128(out[1].add(i) as *mut __m128i, byte2);
            _mm_storeu_si128(out[2].add(i) as *mut __m128i, byte1);
            _mm_storeu_si128(out[3].add(i) as *mut __m128i, byte0);
        }
        i += 16;
    }
    i
}

/// NEON `vld4q_u8` 4-plane byte transpose; same contract as the AVX2 variant.
///
/// # Safety
/// `src.len() >= n * 4` and each `out[k]` points to `>= n` writable bytes.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
unsafe fn shuffle4_msb_first_simd(src: &[u8], out: [*mut u8; 4], n: usize) -> usize {
    use core::arch::aarch64::*;
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: NEON is mandatory on `aarch64`; `i + 16 <= n` and the caller's length
        // guarantees give 64 readable bytes and 16 writable bytes per output plane.
        unsafe {
            let v = vld4q_u8(sp.add(i * 4));
            vst1q_u8(out[0].add(i), v.3);
            vst1q_u8(out[1].add(i), v.2);
            vst1q_u8(out[2].add(i), v.1);
            vst1q_u8(out[3].add(i), v.0);
        }
        i += 16;
    }
    i
}

/// Split 4-byte elements of `src` into four byte planes. `out[0]` receives each element's
/// byte 3, `out[3]` its byte 0 (little-endian MSB-first order, as used by Predictor 3).
///
/// Processes `min(src.len() / 4, out[k].len())` elements.
pub(crate) fn shuffle4_msb_first(src: &[u8], out: [&mut [u8]; 4], simd: Option<SimdToken>) {
    let [o0, o1, o2, o3] = out;
    let n = (src.len() / 4)
        .min(o0.len())
        .min(o1.len())
        .min(o2.len())
        .min(o3.len());
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        target_arch = "x86_64"
    ))]
    if let Some(_simd) = simd {
        // SAFETY: the `SimdToken` proves SIMD availability; `n` bounds the source and every plane.
        i = unsafe {
            shuffle4_msb_first_simd(
                src,
                [
                    o0.as_mut_ptr(),
                    o1.as_mut_ptr(),
                    o2.as_mut_ptr(),
                    o3.as_mut_ptr(),
                ],
                n,
            )
        };
    }
    let _ = simd;
    while i < n {
        o0[i] = src[i * 4 + 3];
        o1[i] = src[i * 4 + 2];
        o2[i] = src[i * 4 + 1];
        o3[i] = src[i * 4];
        i += 1;
    }
}

/// NEON `vld2q_u8` 2-plane byte transpose: `out[0]` receives byte 1 (MSB), `out[1]` receives byte 0 (LSB).
///
/// # Safety
/// `src.len() >= n * 2` and each `out[k]` points to `>= n` writable bytes.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
unsafe fn shuffle2_msb_first_simd(src: &[u8], out: [*mut u8; 2], n: usize) -> usize {
    use core::arch::aarch64::*;
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: NEON is mandatory on `aarch64`; `i + 16 <= n` and caller guarantees give 32
        // readable bytes and 16 writable bytes per output plane.
        unsafe {
            let v = vld2q_u8(sp.add(i * 2));
            vst1q_u8(out[0].add(i), v.1);
            vst1q_u8(out[1].add(i), v.0);
        }
        i += 16;
    }
    i
}

/// Split 2-byte elements of `src` into two byte planes (`out[0]` = byte 1, `out[1]` = byte 0).
pub(crate) fn shuffle2_msb_first(src: &[u8], out: [&mut [u8]; 2], simd: Option<SimdToken>) {
    let [o0, o1] = out;
    let n = (src.len() / 2).min(o0.len()).min(o1.len());
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if let Some(_simd) = simd {
        // SAFETY: the `SimdToken` proves NEON; `n` bounds `src` and both planes.
        i = unsafe { shuffle2_msb_first_simd(src, [o0.as_mut_ptr(), o1.as_mut_ptr()], n) };
    }
    let _ = simd;
    while i < n {
        o0[i] = src[i * 2 + 1];
        o1[i] = src[i * 2];
        i += 1;
    }
}

/// NEON `vld4q_u8` x 2 + `vuzp` 8-plane byte transpose: `out[0]` receives byte 7 (MSB),
/// `out[7]` receives byte 0 (LSB).
///
/// # Safety
/// `src.len() >= n * 8` and each `out[k]` points to `>= n` writable bytes.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
unsafe fn shuffle8_msb_first_simd(src: &[u8], out: [*mut u8; 8], n: usize) -> usize {
    use core::arch::aarch64::*;
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: NEON is mandatory on `aarch64`; `i + 16 <= n` and caller guarantees give 128
        // readable bytes and 16 writable bytes per output plane.
        unsafe {
            let v0 = vld4q_u8(sp.add(i * 8));
            let v1 = vld4q_u8(sp.add(i * 8 + 64));
            vst1q_u8(out[7].add(i), vuzp1q_u8(v0.0, v1.0));
            vst1q_u8(out[3].add(i), vuzp2q_u8(v0.0, v1.0));
            vst1q_u8(out[6].add(i), vuzp1q_u8(v0.1, v1.1));
            vst1q_u8(out[2].add(i), vuzp2q_u8(v0.1, v1.1));
            vst1q_u8(out[5].add(i), vuzp1q_u8(v0.2, v1.2));
            vst1q_u8(out[1].add(i), vuzp2q_u8(v0.2, v1.2));
            vst1q_u8(out[4].add(i), vuzp1q_u8(v0.3, v1.3));
            vst1q_u8(out[0].add(i), vuzp2q_u8(v0.3, v1.3));
        }
        i += 16;
    }
    i
}

/// Split 8-byte elements of `src` into eight byte planes (`out[0]` = byte 7, `out[7]` = byte 0).
pub(crate) fn shuffle8_msb_first(src: &[u8], out: [&mut [u8]; 8], simd: Option<SimdToken>) {
    let [o0, o1, o2, o3, o4, o5, o6, o7] = out;
    let n = (src.len() / 8)
        .min(o0.len())
        .min(o1.len())
        .min(o2.len())
        .min(o3.len())
        .min(o4.len())
        .min(o5.len())
        .min(o6.len())
        .min(o7.len());
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if let Some(_simd) = simd {
        // SAFETY: the `SimdToken` proves NEON; `n` bounds `src` and every plane (each pointer is
        // derived from a disjoint `&mut [u8]` slice via `as_mut_ptr`).
        i = unsafe {
            shuffle8_msb_first_simd(
                src,
                [
                    o0.as_mut_ptr(),
                    o1.as_mut_ptr(),
                    o2.as_mut_ptr(),
                    o3.as_mut_ptr(),
                    o4.as_mut_ptr(),
                    o5.as_mut_ptr(),
                    o6.as_mut_ptr(),
                    o7.as_mut_ptr(),
                ],
                n,
            )
        };
    }
    let _ = simd;
    while i < n {
        let base = i * 8;
        o0[i] = src[base + 7];
        o1[i] = src[base + 6];
        o2[i] = src[base + 5];
        o3[i] = src[base + 4];
        o4[i] = src[base + 3];
        o5[i] = src[base + 2];
        o6[i] = src[base + 1];
        o7[i] = src[base];
        i += 1;
    }
}

#[cfg(test)]
mod neon_gate_tests {
    /// AArch64 targets without the `neon` feature (e.g. `aarch64-unknown-none-softfloat`) or big-endian
    /// must never dispatch to NEON kernels.
    #[cfg(all(
        target_arch = "aarch64",
        not(all(target_feature = "neon", target_endian = "little"))
    ))]
    #[test]
    fn no_neon_feature_means_scalar_dispatch() {
        assert!(!super::SimdToken::detect().is_some());
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    #[test]
    fn neon_feature_enables_simd_dispatch() {
        assert_eq!(
            super::SimdToken::detect().is_some(),
            !cfg!(deltiff_force_scalar)
        );
    }
}
