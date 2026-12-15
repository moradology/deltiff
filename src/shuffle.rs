//! Byte-plane shuffle / unshuffle for `N`-byte elements (Blosc / Zarr `shuffle` style).
//!
//! *Shuffle* splits `N`-byte elements into `N` planes (plane `k` holds byte `k` of every
//! element); *unshuffle* interleaves them back. Element byte `k` is the `k`-th byte in memory.
//!
//! Two API styles are provided:
//!
//! * **Flat buffers**: [`shuffle_bytes`] and [`unshuffle_bytes`] take contiguous `&[u8]` /
//!   `&mut [u8]` buffers and a runtime `elem_size`, storing the `elem_size` byte planes
//!   back-to-back in memory (the standard Blosc / Zarr layout).
//! * **Split planes**: [`shuffle_planes`] and [`unshuffle_planes`] take `[&mut [u8]; N]` /
//!   `[&[u8]; N]` when each plane lives in its own slice.
//! * **Hoisted dispatch**: [`Codec`] resolves SIMD feature detection once before a per-row or
//!   per-block loop.
//!
//! Lengths are checked exactly before anything is written: mismatches return
//! [`Error::LengthMismatch`], and `elem_size == 0` returns [`Error::ZeroElementSize`].
//!
//! `N` / `elem_size` of 2, 4 and 8 dispatch to dedicated kernels: AVX2 (`x86_64`), wasm
//! `simd128` (`wasm32`), and L1-tiled auto-vectorized safe Rust for unshuffle; AVX2 / NEON for
//! shuffle. Any other element width uses a portable scalar loop; `N == 0` fails to compile.
//!
//! # Examples
//! ```
//! use deltiff::shuffle;
//!
//! // Flat-buffer shuffle / unshuffle (contiguous planes):
//! let src = [1u8, 2, 3, 4, 5, 6];
//! let mut shuffled = [0u8; 6];
//! shuffle::shuffle_bytes(&src, &mut shuffled, 2)?;
//! assert_eq!(shuffled, [1, 3, 5, 2, 4, 6]);
//!
//! let mut back = [0u8; 6];
//! shuffle::unshuffle_bytes(&shuffled, &mut back, 2)?;
//! assert_eq!(back, src);
//!
//! // Split-plane shuffle / unshuffle:
//! let (mut p0, mut p1) = ([0u8; 3], [0u8; 3]);
//! shuffle::shuffle_planes(&src, [&mut p0, &mut p1])?;
//! assert_eq!((p0, p1), ([1, 3, 5], [2, 4, 6]));
//! # Ok::<(), deltiff::Error>(())
//! ```

use crate::rows::{SimdToken, shuffle2_msb_first, shuffle4_msb_first, shuffle8_msb_first};
use crate::{Error, Result};

// ---------------------------------------------------------------------------
// AVX2 unshuffle kernels (x86_64)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    /// AVX2 2-byte unshuffle: interleaves `p0` and `p1` into `dst[..count * 2]`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn unshuffle_planes_2(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
        let count = p0.len().min(p1.len()).min(dst.len() / 2);
        let n_chunks = count / 32;
        let p0_ptr = p0.as_ptr();
        let p1_ptr = p1.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        for i in 0..n_chunks {
            let off = i * 32;
            // SAFETY: `off + 32 <= count <= p0.len(), p1.len()` and
            // `off * 2 + 64 <= count * 2 <= dst.len()`; loads/stores are unaligned.
            unsafe {
                let v0 = _mm256_loadu_si256(p0_ptr.add(off).cast::<__m256i>());
                let v1 = _mm256_loadu_si256(p1_ptr.add(off).cast::<__m256i>());
                let lo = _mm256_unpacklo_epi8(v0, v1);
                let hi = _mm256_unpackhi_epi8(v0, v1);
                let out0 = _mm256_permute2x128_si256::<0x20>(lo, hi);
                let out1 = _mm256_permute2x128_si256::<0x31>(lo, hi);
                _mm256_storeu_si256(dst_ptr.add(off * 2).cast::<__m256i>(), out0);
                _mm256_storeu_si256(dst_ptr.add(off * 2 + 32).cast::<__m256i>(), out1);
            }
        }

        let done = n_chunks * 32;
        for (j, out) in dst[done * 2..count * 2]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            let i = done + j;
            out[0] = p0[i];
            out[1] = p1[i];
        }
    }

    /// AVX2 4-byte unshuffle: interleaves 4 byte planes into `dst[..count * 4]`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn unshuffle_planes_4(
        p0: &[u8],
        p1: &[u8],
        p2: &[u8],
        p3: &[u8],
        dst: &mut [u8],
    ) {
        let count = p0
            .len()
            .min(p1.len())
            .min(p2.len())
            .min(p3.len())
            .min(dst.len() / 4);
        let n_chunks = count / 32;
        let p0_ptr = p0.as_ptr();
        let p1_ptr = p1.as_ptr();
        let p2_ptr = p2.as_ptr();
        let p3_ptr = p3.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        for i in 0..n_chunks {
            let off = i * 32;
            // SAFETY: `off + 32 <= count <= p{0..3}.len()` and
            // `off * 4 + 128 <= count * 4 <= dst.len()`; loads/stores are unaligned.
            unsafe {
                let v0 = _mm256_loadu_si256(p0_ptr.add(off).cast::<__m256i>());
                let v1 = _mm256_loadu_si256(p1_ptr.add(off).cast::<__m256i>());
                let v2 = _mm256_loadu_si256(p2_ptr.add(off).cast::<__m256i>());
                let v3 = _mm256_loadu_si256(p3_ptr.add(off).cast::<__m256i>());

                let a0 = _mm256_unpacklo_epi8(v0, v1);
                let a1 = _mm256_unpackhi_epi8(v0, v1);
                let b0 = _mm256_unpacklo_epi8(v2, v3);
                let b1 = _mm256_unpackhi_epi8(v2, v3);

                let c0 = _mm256_unpacklo_epi16(a0, b0);
                let c1 = _mm256_unpackhi_epi16(a0, b0);
                let c2 = _mm256_unpacklo_epi16(a1, b1);
                let c3 = _mm256_unpackhi_epi16(a1, b1);

                let out0 = _mm256_permute2x128_si256::<0x20>(c0, c1);
                let out1 = _mm256_permute2x128_si256::<0x20>(c2, c3);
                let out2 = _mm256_permute2x128_si256::<0x31>(c0, c1);
                let out3 = _mm256_permute2x128_si256::<0x31>(c2, c3);

                let d = dst_ptr.add(off * 4);
                _mm256_storeu_si256(d.cast::<__m256i>(), out0);
                _mm256_storeu_si256(d.add(32).cast::<__m256i>(), out1);
                _mm256_storeu_si256(d.add(64).cast::<__m256i>(), out2);
                _mm256_storeu_si256(d.add(96).cast::<__m256i>(), out3);
            }
        }

        let done = n_chunks * 32;
        for (j, out) in dst[done * 4..count * 4]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            let i = done + j;
            out[0] = p0[i];
            out[1] = p1[i];
            out[2] = p2[i];
            out[3] = p3[i];
        }
    }

    /// AVX2 8-byte unshuffle: interleaves 8 byte planes into `dst[..count * 8]`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn unshuffle_planes_8(planes: [&[u8]; 8], dst: &mut [u8]) {
        let count = planes
            .iter()
            .map(|p| p.len())
            .fold(dst.len() / 8, usize::min);
        let n_chunks = count / 32;
        let ptrs: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
        let dst_ptr = dst.as_mut_ptr();

        for i in 0..n_chunks {
            let off = i * 32;
            // SAFETY: `off + 32 <= count <= planes[b].len()` and
            // `off * 8 + 256 <= count * 8 <= dst.len()`; loads/stores are unaligned.
            unsafe {
                let v0 = _mm256_loadu_si256(ptrs[0].add(off).cast::<__m256i>());
                let v1 = _mm256_loadu_si256(ptrs[1].add(off).cast::<__m256i>());
                let v2 = _mm256_loadu_si256(ptrs[2].add(off).cast::<__m256i>());
                let v3 = _mm256_loadu_si256(ptrs[3].add(off).cast::<__m256i>());

                let a0 = _mm256_unpacklo_epi8(v0, v1);
                let a1 = _mm256_unpackhi_epi8(v0, v1);
                let b0 = _mm256_unpacklo_epi8(v2, v3);
                let b1 = _mm256_unpackhi_epi8(v2, v3);

                let c0 = _mm256_unpacklo_epi16(a0, b0);
                let c1 = _mm256_unpackhi_epi16(a0, b0);
                let c2 = _mm256_unpacklo_epi16(a1, b1);
                let c3 = _mm256_unpackhi_epi16(a1, b1);

                let v4 = _mm256_loadu_si256(ptrs[4].add(off).cast::<__m256i>());
                let v5 = _mm256_loadu_si256(ptrs[5].add(off).cast::<__m256i>());
                let v6 = _mm256_loadu_si256(ptrs[6].add(off).cast::<__m256i>());
                let v7 = _mm256_loadu_si256(ptrs[7].add(off).cast::<__m256i>());

                let a2 = _mm256_unpacklo_epi8(v4, v5);
                let a3 = _mm256_unpackhi_epi8(v4, v5);
                let b2 = _mm256_unpacklo_epi8(v6, v7);
                let b3 = _mm256_unpackhi_epi8(v6, v7);

                let d0 = _mm256_unpacklo_epi16(a2, b2);
                let d1 = _mm256_unpackhi_epi16(a2, b2);
                let d2 = _mm256_unpacklo_epi16(a3, b3);
                let d3 = _mm256_unpackhi_epi16(a3, b3);

                let e0 = _mm256_unpacklo_epi32(c0, d0);
                let e1 = _mm256_unpackhi_epi32(c0, d0);
                let e2 = _mm256_unpacklo_epi32(c1, d1);
                let e3 = _mm256_unpackhi_epi32(c1, d1);
                let e4 = _mm256_unpacklo_epi32(c2, d2);
                let e5 = _mm256_unpackhi_epi32(c2, d2);
                let e6 = _mm256_unpacklo_epi32(c3, d3);
                let e7 = _mm256_unpackhi_epi32(c3, d3);

                let out = [
                    _mm256_permute2x128_si256::<0x20>(e0, e1),
                    _mm256_permute2x128_si256::<0x20>(e2, e3),
                    _mm256_permute2x128_si256::<0x20>(e4, e5),
                    _mm256_permute2x128_si256::<0x20>(e6, e7),
                    _mm256_permute2x128_si256::<0x31>(e0, e1),
                    _mm256_permute2x128_si256::<0x31>(e2, e3),
                    _mm256_permute2x128_si256::<0x31>(e4, e5),
                    _mm256_permute2x128_si256::<0x31>(e6, e7),
                ];
                let d = dst_ptr.add(off * 8);
                for (k, v) in out.into_iter().enumerate() {
                    _mm256_storeu_si256(d.add(k * 32).cast::<__m256i>(), v);
                }
            }
        }

        let done = n_chunks * 32;
        for (j, out) in dst[done * 8..count * 8]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .enumerate()
        {
            let i = done + j;
            for b in 0..8 {
                out[b] = planes[b][i];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Portable L1-tiled safe Rust helpers (auto-vectorized on NEON / SSE2 / scalar)
// ---------------------------------------------------------------------------

#[inline(always)]
fn pair_u8_to_u16<const T: usize>(p0: &[u8; T], p1: &[u8; T], out: &mut [u16; T]) {
    for i in 0..T {
        out[i] = u16::from_le_bytes([p0[i], p1[i]]);
    }
}

#[inline(always)]
fn pair_u16_to_u32<const T: usize>(lo: &[u16; T], hi: &[u16; T], out: &mut [u32; T]) {
    for i in 0..T {
        out[i] = u32::from(lo[i]) | (u32::from(hi[i]) << 16);
    }
}

#[inline(always)]
fn pair_u32_to_u64<const T: usize>(lo: &[u32; T], hi: &[u32; T], out: &mut [u64; T]) {
    for i in 0..T {
        out[i] = u64::from(lo[i]) | (u64::from(hi[i]) << 32);
    }
}

#[inline(always)]
fn pack_4_tile<const T: usize>(
    p0: &[u8; T],
    p1: &[u8; T],
    p2: &[u8; T],
    p3: &[u8; T],
    out: &mut [u32; T],
) {
    let mut lo = [0u16; T];
    let mut hi = [0u16; T];
    pair_u8_to_u16(p0, p1, &mut lo);
    pair_u8_to_u16(p2, p3, &mut hi);
    pair_u16_to_u32(&lo, &hi, out);
}

#[inline(always)]
fn pack_8_tile<const T: usize>(planes: [&[u8; T]; 8], out: &mut [u64; T]) {
    let mut lo = [0u32; T];
    let mut hi = [0u32; T];
    pack_4_tile(planes[0], planes[1], planes[2], planes[3], &mut lo);
    pack_4_tile(planes[4], planes[5], planes[6], planes[7], &mut hi);
    pair_u32_to_u64(&lo, &hi, out);
}

// ---------------------------------------------------------------------------
// Dispatched 2/4/8-plane unshuffle kernels (also used by predictor3 chunky)
// ---------------------------------------------------------------------------

/// Interleave two byte planes (`p0`, `p1`) of length `count` into `dst[..count * 2]`.
#[inline]
pub(crate) fn unshuffle_planes_2(p0: &[u8], p1: &[u8], dst: &mut [u8], simd: Option<SimdToken>) {
    #[cfg(target_arch = "x86_64")]
    if simd.is_some() {
        // SAFETY: `SimdToken` proves AVX2 support on this CPU.
        unsafe { avx2::unshuffle_planes_2(p0, p1, dst) };
        return;
    }

    let count = p0.len().min(p1.len()).min(dst.len() / 2);
    #[cfg_attr(
        not(all(target_arch = "wasm32", target_feature = "simd128")),
        allow(unused_mut)
    )]
    let mut i = 0usize;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if simd.is_some() {
        use core::arch::wasm32::*;
        let a_ptr = p0.as_ptr();
        let b_ptr = p1.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        while i + 16 <= count {
            // SAFETY: `i + 16 <= count <= p0.len(), p1.len()` gives 16 readable bytes in each
            // plane, and `count <= dst.len() / 2` gives 32 writable bytes at `i * 2`.
            // `v128_load`/`v128_store` are unaligned.
            unsafe {
                let a = v128_load(a_ptr.add(i) as *const v128);
                let b = v128_load(b_ptr.add(i) as *const v128);
                let lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b);
                let hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        a, b,
                    );
                v128_store(d_ptr.add(i * 2) as *mut v128, lo);
                v128_store(d_ptr.add(i * 2 + 16) as *mut v128, hi);
            }
            i += 16;
        }
    }
    let _ = simd;

    for (j, out) in dst[i * 2..count * 2]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        let idx = i + j;
        out[0] = p0[idx];
        out[1] = p1[idx];
    }
}

/// Interleave four byte planes (`p0..p3`) of length `count` into `dst[..count * 4]`.
#[inline]
pub(crate) fn unshuffle_planes_4(
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    dst: &mut [u8],
    simd: Option<SimdToken>,
) {
    #[cfg(target_arch = "x86_64")]
    if simd.is_some() {
        // SAFETY: `SimdToken` proves AVX2 support on this CPU.
        unsafe { avx2::unshuffle_planes_4(p0, p1, p2, p3, dst) };
        return;
    }

    let count = p0
        .len()
        .min(p1.len())
        .min(p2.len())
        .min(p3.len())
        .min(dst.len() / 4);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if simd.is_some() {
        use core::arch::wasm32::*;
        let p0_ptr = p0.as_ptr();
        let p1_ptr = p1.as_ptr();
        let p2_ptr = p2.as_ptr();
        let p3_ptr = p3.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= count {
            // SAFETY: `i + 16 <= count <= p*.len()` gives 16 readable bytes in each plane, and
            // `count <= dst.len() / 4` gives 64 writable bytes at `i * 4`. Accesses are unaligned.
            unsafe {
                let a = v128_load(p0_ptr.add(i) as *const v128);
                let b = v128_load(p1_ptr.add(i) as *const v128);
                let c = v128_load(p2_ptr.add(i) as *const v128);
                let d = v128_load(p3_ptr.add(i) as *const v128);

                let ab_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b);
                let ab_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        a, b,
                    );
                let cd_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(c, d);
                let cd_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        c, d,
                    );

                let out0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(ab_lo, cd_lo);
                let out1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(ab_lo, cd_lo);
                let out2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(ab_hi, cd_hi);
                let out3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(ab_hi, cd_hi);

                let base = d_ptr.add(i * 4);
                v128_store(base as *mut v128, out0);
                v128_store(base.add(16) as *mut v128, out1);
                v128_store(base.add(32) as *mut v128, out2);
                v128_store(base.add(48) as *mut v128, out3);
            }
            i += 16;
        }
        for (j, out) in dst[i * 4..count * 4]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            let idx = i + j;
            out[0] = p0[idx];
            out[1] = p1[idx];
            out[2] = p2[idx];
            out[3] = p3[idx];
        }
        return;
    }
    let _ = simd;

    // L1-resident 64-element tiled safe Rust interleave (auto-vectorizes on NEON / SSE2).
    const T: usize = 64;
    let c0 = p0[..count].as_chunks::<T>().0;
    let c1 = p1[..count].as_chunks::<T>().0;
    let c2 = p2[..count].as_chunks::<T>().0;
    let c3 = p3[..count].as_chunks::<T>().0;
    let (dst_tiles, dst_rem) = dst[..count * 4].as_chunks_mut::<{ T * 4 }>();
    let mut words = [0u32; T];

    for (idx, out_tile) in dst_tiles.iter_mut().enumerate() {
        pack_4_tile(&c0[idx], &c1[idx], &c2[idx], &c3[idx], &mut words);
        for (slot, &w) in out_tile.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
            *slot = w.to_le_bytes();
        }
    }

    let done = dst_tiles.len() * T;
    for (j, out) in dst_rem.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let idx = done + j;
        out[0] = p0[idx];
        out[1] = p1[idx];
        out[2] = p2[idx];
        out[3] = p3[idx];
    }
}

/// Interleave eight byte planes (`planes[0..8]`) of length `count` into `dst[..count * 8]`.
#[inline]
pub(crate) fn unshuffle_planes_8(planes: [&[u8]; 8], dst: &mut [u8], simd: Option<SimdToken>) {
    #[cfg(target_arch = "x86_64")]
    if simd.is_some() {
        // SAFETY: `SimdToken` proves AVX2 support on this CPU.
        unsafe { avx2::unshuffle_planes_8(planes, dst) };
        return;
    }

    let mut count = dst.len() / 8;
    for p in &planes {
        count = count.min(p.len());
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if simd.is_some() {
        use core::arch::wasm32::*;
        let d_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= count {
            // SAFETY: `i + 16 <= count <= planes[k].len()` gives 16 readable bytes in each plane,
            // and `count <= dst.len() / 8` gives 128 writable bytes at `i * 8`. Accesses are
            // unaligned.
            unsafe {
                let p0 = v128_load(planes[0].as_ptr().add(i) as *const v128);
                let p1 = v128_load(planes[1].as_ptr().add(i) as *const v128);
                let p2 = v128_load(planes[2].as_ptr().add(i) as *const v128);
                let p3 = v128_load(planes[3].as_ptr().add(i) as *const v128);
                let p4 = v128_load(planes[4].as_ptr().add(i) as *const v128);
                let p5 = v128_load(planes[5].as_ptr().add(i) as *const v128);
                let p6 = v128_load(planes[6].as_ptr().add(i) as *const v128);
                let p7 = v128_load(planes[7].as_ptr().add(i) as *const v128);

                // Stage 1: zip bytes into 16-bit pairs
                let s01_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p0, p1);
                let s01_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        p0, p1,
                    );
                let s23_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p2, p3);
                let s23_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        p2, p3,
                    );
                let s45_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p4, p5);
                let s45_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        p4, p5,
                    );
                let s67_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p6, p7);
                let s67_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        p6, p7,
                    );

                // Stage 2: zip 16-bit pairs into 32-bit quads
                let q0_0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s01_lo, s23_lo);
                let q0_1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s01_lo, s23_lo);
                let q0_2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s01_hi, s23_hi);
                let q0_3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s01_hi, s23_hi);

                let q1_0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s45_lo, s67_lo);
                let q1_1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s45_lo, s67_lo);
                let q1_2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s45_hi, s67_hi);
                let q1_3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s45_hi, s67_hi);

                // Stage 3: zip 32-bit quads into 64-bit elements
                let base = d_ptr.add(i * 8);
                v128_store(base as *mut v128, i32x4_shuffle::<0, 4, 1, 5>(q0_0, q1_0));
                v128_store(
                    base.add(16) as *mut v128,
                    i32x4_shuffle::<2, 6, 3, 7>(q0_0, q1_0),
                );
                v128_store(
                    base.add(32) as *mut v128,
                    i32x4_shuffle::<0, 4, 1, 5>(q0_1, q1_1),
                );
                v128_store(
                    base.add(48) as *mut v128,
                    i32x4_shuffle::<2, 6, 3, 7>(q0_1, q1_1),
                );
                v128_store(
                    base.add(64) as *mut v128,
                    i32x4_shuffle::<0, 4, 1, 5>(q0_2, q1_2),
                );
                v128_store(
                    base.add(80) as *mut v128,
                    i32x4_shuffle::<2, 6, 3, 7>(q0_2, q1_2),
                );
                v128_store(
                    base.add(96) as *mut v128,
                    i32x4_shuffle::<0, 4, 1, 5>(q0_3, q1_3),
                );
                v128_store(
                    base.add(112) as *mut v128,
                    i32x4_shuffle::<2, 6, 3, 7>(q0_3, q1_3),
                );
            }
            i += 16;
        }
        for (j, out) in dst[i * 8..count * 8]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .enumerate()
        {
            let idx = i + j;
            for b in 0..8 {
                out[b] = planes[b][idx];
            }
        }
        return;
    }
    let _ = simd;

    // L1-resident 64-element tiled safe Rust interleave (auto-vectorizes on NEON / SSE2).
    const T: usize = 64;
    let chunks: [&[[u8; T]]; 8] = core::array::from_fn(|b| planes[b][..count].as_chunks::<T>().0);
    let (dst_tiles, dst_rem) = dst[..count * 8].as_chunks_mut::<{ T * 8 }>();
    let mut words = [0u64; T];

    for (idx, out_tile) in dst_tiles.iter_mut().enumerate() {
        pack_8_tile(core::array::from_fn(|b| &chunks[b][idx]), &mut words);
        for (slot, &w) in out_tile.as_chunks_mut::<8>().0.iter_mut().zip(words.iter()) {
            *slot = w.to_le_bytes();
        }
    }

    let done = dst_tiles.len() * T;
    for (j, out) in dst_rem.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let idx = done + j;
        for b in 0..8 {
            out[b] = planes[b][idx];
        }
    }
}

/// Interleave sixteen byte planes (`planes[0..16]`) of length `count` into `dst[..count * 16]`.
#[inline]
pub(crate) fn unshuffle_planes_16(planes: [&[u8]; 16], dst: &mut [u8]) {
    let mut count = dst.len() / 16;
    for p in &planes {
        count = count.min(p.len());
    }

    // L1-resident 64-element tiled safe Rust interleave (auto-vectorizes on NEON / SSE2).
    const T: usize = 64;
    let chunks: [&[[u8; T]]; 16] = core::array::from_fn(|b| planes[b][..count].as_chunks::<T>().0);
    let (dst_tiles, dst_rem) = dst[..count * 16].as_chunks_mut::<{ T * 16 }>();
    let mut lo = [0u64; T];
    let mut hi = [0u64; T];

    for (idx, out_tile) in dst_tiles.iter_mut().enumerate() {
        pack_8_tile(core::array::from_fn(|b| &chunks[b][idx]), &mut lo);
        pack_8_tile(core::array::from_fn(|b| &chunks[b + 8][idx]), &mut hi);
        for (slot, (&w0, &w1)) in out_tile
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(lo.iter().zip(hi.iter()))
        {
            slot[..8].copy_from_slice(&w0.to_le_bytes());
            slot[8..].copy_from_slice(&w1.to_le_bytes());
        }
    }

    let done = dst_tiles.len() * T;
    for (j, out) in dst_rem.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let idx = done + j;
        for b in 0..16 {
            out[b] = planes[b][idx];
        }
    }
}

/// Split two-byte elements of `src` into byte planes `p0` (byte 0) and `p1` (byte 1).
#[inline]
fn shuffle_planes_2(src: &[u8], p0: &mut [u8], p1: &mut [u8], simd: Option<SimdToken>) {
    shuffle2_msb_first(src, [p1, p0], simd);
}

/// Split four-byte elements of `src` into byte planes (`p0` = byte 0 ... `p3` = byte 3).
#[inline]
fn shuffle_planes_4(
    src: &[u8],
    p0: &mut [u8],
    p1: &mut [u8],
    p2: &mut [u8],
    p3: &mut [u8],
    simd: Option<SimdToken>,
) {
    shuffle4_msb_first(src, [p3, p2, p1, p0], simd);
}

/// Split eight-byte elements of `src` into byte planes (`p0` = byte 0 ... `p7` = byte 7).
#[inline]
fn shuffle_planes_8(src: &[u8], planes: [&mut [u8]; 8], simd: Option<SimdToken>) {
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    shuffle8_msb_first(src, [p7, p6, p5, p4, p3, p2, p1, p0], simd);
}

/// Check that every plane has the same length `count` and the interleaved buffer is exactly
/// `count * N` bytes.
#[inline]
fn check_lengths<const N: usize>(interleaved: usize, planes: [usize; N]) -> Result<()> {
    const { assert!(N > 0, "shuffle element width N must be at least 1") };
    let count = planes[0];
    for got in planes {
        if got != count {
            return Err(Error::LengthMismatch {
                expected: count,
                got,
            });
        }
    }
    if count.checked_mul(N) != Some(interleaved) {
        return Err(Error::LengthMismatch {
            expected: count.saturating_mul(N),
            got: interleaved,
        });
    }
    Ok(())
}

/// Validate flat-buffer shuffle/unshuffle lengths: `elem_size >= 1`, `src.len() == dst.len()`,
/// and `src.len()` is a multiple of `elem_size`. Returns the element count (`src.len() / elem_size`).
#[inline]
fn check_flat_lengths(src_len: usize, dst_len: usize, elem_size: usize) -> Result<usize> {
    if elem_size == 0 {
        return Err(Error::ZeroElementSize);
    }
    if src_len != dst_len {
        return Err(Error::LengthMismatch {
            expected: src_len,
            got: dst_len,
        });
    }
    if !src_len.is_multiple_of(elem_size) {
        let expected = src_len
            .checked_next_multiple_of(elem_size)
            .unwrap_or((src_len / elem_size) * elem_size);
        return Err(Error::LengthMismatch {
            expected,
            got: src_len,
        });
    }
    Ok(src_len / elem_size)
}

// ---------------------------------------------------------------------------
// Hoisted SIMD shuffle/unshuffle codec
// ---------------------------------------------------------------------------

/// Pre-dispatched byte-plane shuffle / unshuffle codec.
///
/// Constructing a `Codec` resolves SIMD feature detection once, so per-row or per-block loops
/// avoid repeated CPU feature checks. `Codec` is a lightweight `Copy` value with no heap
/// allocations.
///
/// # Examples
/// ```
/// use deltiff::shuffle;
///
/// let codec = shuffle::Codec::new();
/// let src = [0x11u8, 0x22, 0x33, 0x44, 0xAA, 0xBB, 0xCC, 0xDD];
/// let mut shuffled = [0u8; 8];
/// codec.shuffle_bytes(&src, &mut shuffled, 4)?;
/// assert_eq!(shuffled, [0x11, 0xAA, 0x22, 0xBB, 0x33, 0xCC, 0x44, 0xDD]);
///
/// let mut back = [0u8; 8];
/// codec.unshuffle_bytes(&shuffled, &mut back, 4)?;
/// assert_eq!(back, src);
/// # Ok::<(), deltiff::Error>(())
/// ```
///
/// Equality and hashing ignore the detected SIMD backend.
#[derive(Debug, Clone, Copy)]
pub struct Codec {
    simd: Option<SimdToken>,
}

impl Default for Codec {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for Codec {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for Codec {}

impl core::hash::Hash for Codec {
    fn hash<H: core::hash::Hasher>(&self, _state: &mut H) {
        // The backend is the only field, so every codec has the same configuration.
    }
}

impl Codec {
    /// Detect SIMD features once and create a shuffle/unshuffle codec.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            simd: SimdToken::detect(),
        }
    }

    #[cfg(test)]
    pub(crate) const fn scalar() -> Self {
        Self { simd: None }
    }

    /// Split the `N`-byte elements of `src` into `N` byte planes: `planes[k][i]` receives byte `k`
    /// of element `i`.
    ///
    /// # Errors
    /// [`Error::LengthMismatch`] unless every plane has the same length and `src.len()` is exactly
    /// `N` times that; nothing is written in that case.
    #[inline]
    pub fn shuffle_planes<const N: usize>(&self, src: &[u8], planes: [&mut [u8]; N]) -> Result<()> {
        let mut planes = planes;
        check_lengths(src.len(), planes.each_ref().map(|p| p.len()))?;
        match &mut planes[..] {
            [p0] => p0.copy_from_slice(src),
            [p0, p1] => shuffle_planes_2(src, p0, p1, self.simd),
            [p0, p1, p2, p3] => shuffle_planes_4(src, p0, p1, p2, p3, self.simd),
            [p0, p1, p2, p3, p4, p5, p6, p7] => {
                shuffle_planes_8(src, [p0, p1, p2, p3, p4, p5, p6, p7], self.simd);
            }
            planes => {
                for (i, e) in src.as_chunks::<N>().0.iter().enumerate() {
                    for (plane, &byte) in planes.iter_mut().zip(e) {
                        plane[i] = byte;
                    }
                }
            }
        }
        Ok(())
    }

    /// Interleave `N` byte planes into `N`-byte elements: byte `k` of element `i` in `dst` is
    /// `planes[k][i]`. The inverse of [`Self::shuffle_planes`].
    ///
    /// # Errors
    /// [`Error::LengthMismatch`] unless every plane has the same length and `dst.len()` is exactly
    /// `N` times that; nothing is written in that case.
    #[inline]
    pub fn unshuffle_planes<const N: usize>(
        &self,
        planes: [&[u8]; N],
        dst: &mut [u8],
    ) -> Result<()> {
        check_lengths(dst.len(), planes.map(<[u8]>::len))?;
        match planes[..] {
            [p0] => dst.copy_from_slice(p0),
            [p0, p1] => unshuffle_planes_2(p0, p1, dst, self.simd),
            [p0, p1, p2, p3] => unshuffle_planes_4(p0, p1, p2, p3, dst, self.simd),
            [p0, p1, p2, p3, p4, p5, p6, p7] => {
                unshuffle_planes_8([p0, p1, p2, p3, p4, p5, p6, p7], dst, self.simd);
            }
            [
                p0,
                p1,
                p2,
                p3,
                p4,
                p5,
                p6,
                p7,
                p8,
                p9,
                p10,
                p11,
                p12,
                p13,
                p14,
                p15,
            ] => {
                unshuffle_planes_16(
                    [
                        p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15,
                    ],
                    dst,
                );
            }
            _ => {
                for (i, out) in dst.as_chunks_mut::<N>().0.iter_mut().enumerate() {
                    for (o, plane) in out.iter_mut().zip(&planes) {
                        *o = plane[i];
                    }
                }
            }
        }
        Ok(())
    }

    /// Split `elem_size`-byte elements of `src` into `elem_size` contiguous byte planes in `dst`.
    ///
    /// With `count = src.len() / elem_size`, byte `k` of element `i` is written to
    /// `dst[k * count + i]`.
    ///
    /// # Errors
    /// [`Error::ZeroElementSize`] if `elem_size == 0`; [`Error::LengthMismatch`] if
    /// `src.len() != dst.len()` or `src.len()` is not a multiple of `elem_size`. Nothing is
    /// written on error.
    #[inline]
    pub fn shuffle_bytes(&self, src: &[u8], dst: &mut [u8], elem_size: usize) -> Result<()> {
        let count = check_flat_lengths(src.len(), dst.len(), elem_size)?;
        if count == 0 {
            return Ok(());
        }
        match elem_size {
            1 => dst.copy_from_slice(src),
            2 => {
                let (p0, p1) = dst.split_at_mut(count);
                shuffle_planes_2(src, p0, p1, self.simd);
            }
            4 => {
                let (p0, rest) = dst.split_at_mut(count);
                let (p1, rest) = rest.split_at_mut(count);
                let (p2, p3) = rest.split_at_mut(count);
                shuffle_planes_4(src, p0, p1, p2, p3, self.simd);
            }
            8 => {
                let (p0, rest) = dst.split_at_mut(count);
                let (p1, rest) = rest.split_at_mut(count);
                let (p2, rest) = rest.split_at_mut(count);
                let (p3, rest) = rest.split_at_mut(count);
                let (p4, rest) = rest.split_at_mut(count);
                let (p5, rest) = rest.split_at_mut(count);
                let (p6, p7) = rest.split_at_mut(count);
                shuffle_planes_8(src, [p0, p1, p2, p3, p4, p5, p6, p7], self.simd);
            }
            _ => {
                for i in 0..count {
                    let base = i * elem_size;
                    for k in 0..elem_size {
                        dst[k * count + i] = src[base + k];
                    }
                }
            }
        }
        Ok(())
    }

    /// Interleave `elem_size` contiguous byte planes in `src` into `elem_size`-byte elements in
    /// `dst`; the inverse of [`Self::shuffle_bytes`].
    ///
    /// With `count = src.len() / elem_size`, byte `k` of element `i` is read from
    /// `src[k * count + i]` and written to `dst[i * elem_size + k]`.
    ///
    /// # Errors
    /// [`Error::ZeroElementSize`] if `elem_size == 0`; [`Error::LengthMismatch`] if
    /// `src.len() != dst.len()` or `src.len()` is not a multiple of `elem_size`. Nothing is
    /// written on error.
    #[inline]
    pub fn unshuffle_bytes(&self, src: &[u8], dst: &mut [u8], elem_size: usize) -> Result<()> {
        let count = check_flat_lengths(src.len(), dst.len(), elem_size)?;
        if count == 0 {
            return Ok(());
        }
        match elem_size {
            1 => dst.copy_from_slice(src),
            2 => unshuffle_planes_2(&src[..count], &src[count..2 * count], dst, self.simd),
            4 => unshuffle_planes_4(
                &src[..count],
                &src[count..2 * count],
                &src[2 * count..3 * count],
                &src[3 * count..4 * count],
                dst,
                self.simd,
            ),
            8 => unshuffle_planes_8(
                core::array::from_fn(|k| &src[k * count..(k + 1) * count]),
                dst,
                self.simd,
            ),
            16 => unshuffle_planes_16(
                core::array::from_fn(|k| &src[k * count..(k + 1) * count]),
                dst,
            ),
            _ => {
                for i in 0..count {
                    let base = i * elem_size;
                    for k in 0..elem_size {
                        dst[base + k] = src[k * count + i];
                    }
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

/// Split the `N`-byte elements of `src` into `N` byte planes: `planes[k][i]` receives byte `k`
/// of element `i`.
///
/// For calling in a tight per-row or per-block loop, prefer [`Codec`] to hoist SIMD feature
/// detection. For contiguous flat buffers, prefer [`shuffle_bytes`].
///
/// # Errors
/// [`Error::LengthMismatch`] unless every plane has the same length and `src.len()` is exactly
/// `N` times that; nothing is written in that case.
///
/// # Examples
/// ```
/// use deltiff::{shuffle, Error};
///
/// let src = [0x11u8, 0x22, 0x33, 0x44, 0xAA, 0xBB, 0xCC, 0xDD];
/// let mut p = [[0u8; 2]; 4];
/// let [p0, p1, p2, p3] = &mut p;
/// shuffle::shuffle_planes(&src, [p0, p1, p2, p3])?;
/// assert_eq!(p, [[0x11, 0xAA], [0x22, 0xBB], [0x33, 0xCC], [0x44, 0xDD]]);
///
/// let (mut a, mut b) = ([0u8; 4], [0u8; 4]);
/// assert_eq!(
///     shuffle::shuffle_planes(&src[..7], [&mut a, &mut b]),
///     Err(Error::LengthMismatch { expected: 8, got: 7 }),
/// );
/// # Ok::<(), Error>(())
/// ```
#[inline]
pub fn shuffle_planes<const N: usize>(src: &[u8], planes: [&mut [u8]; N]) -> Result<()> {
    Codec::new().shuffle_planes(src, planes)
}

/// Interleave `N` byte planes into `N`-byte elements: byte `k` of element `i` in `dst` is
/// `planes[k][i]`. The inverse of [`shuffle_planes`].
///
/// For calling in a tight per-row or per-block loop, prefer [`Codec`] to hoist SIMD feature
/// detection. For contiguous flat buffers, prefer [`unshuffle_bytes`].
///
/// # Errors
/// [`Error::LengthMismatch`] unless every plane has the same length and `dst.len()` is exactly
/// `N` times that; nothing is written in that case.
///
/// # Examples
/// ```
/// use deltiff::shuffle;
///
/// let planes: [&[u8]; 4] = [&[0x11, 0xAA], &[0x22, 0xBB], &[0x33, 0xCC], &[0x44, 0xDD]];
/// let mut dst = [0u8; 8];
/// shuffle::unshuffle_planes(planes, &mut dst)?;
/// assert_eq!(dst, [0x11, 0x22, 0x33, 0x44, 0xAA, 0xBB, 0xCC, 0xDD]);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
pub fn unshuffle_planes<const N: usize>(planes: [&[u8]; N], dst: &mut [u8]) -> Result<()> {
    Codec::new().unshuffle_planes(planes, dst)
}

/// Split `elem_size`-byte elements of `src` into `elem_size` contiguous byte planes in `dst`.
///
/// With `count = src.len() / elem_size`, byte `k` of element `i` is written to
/// `dst[k * count + i]`. For calling in a tight loop, prefer [`Codec::shuffle_bytes`].
///
/// # Errors
/// [`Error::ZeroElementSize`] if `elem_size == 0`; [`Error::LengthMismatch`] if
/// `src.len() != dst.len()` or `src.len()` is not a multiple of `elem_size`. Nothing is written
/// on error.
///
/// # Examples
/// ```
/// use deltiff::shuffle;
///
/// let src = [0x11u8, 0x22, 0x33, 0x44, 0xAA, 0xBB, 0xCC, 0xDD];
/// let mut dst = [0u8; 8];
/// shuffle::shuffle_bytes(&src, &mut dst, 4)?;
/// assert_eq!(dst, [0x11, 0xAA, 0x22, 0xBB, 0x33, 0xCC, 0x44, 0xDD]);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
pub fn shuffle_bytes(src: &[u8], dst: &mut [u8], elem_size: usize) -> Result<()> {
    Codec::new().shuffle_bytes(src, dst, elem_size)
}

/// Interleave `elem_size` contiguous byte planes in `src` into `elem_size`-byte elements in
/// `dst`; the inverse of [`shuffle_bytes`].
///
/// With `count = src.len() / elem_size`, byte `k` of element `i` is read from
/// `src[k * count + i]` and written to `dst[i * elem_size + k]`. For calling in a tight loop,
/// prefer [`Codec::unshuffle_bytes`].
///
/// # Errors
/// [`Error::ZeroElementSize`] if `elem_size == 0`; [`Error::LengthMismatch`] if
/// `src.len() != dst.len()` or `src.len()` is not a multiple of `elem_size`. Nothing is written
/// on error.
///
/// # Examples
/// ```
/// use deltiff::shuffle;
///
/// let shuffled = [0x11u8, 0xAA, 0x22, 0xBB, 0x33, 0xCC, 0x44, 0xDD];
/// let mut dst = [0u8; 8];
/// shuffle::unshuffle_bytes(&shuffled, &mut dst, 4)?;
/// assert_eq!(dst, [0x11, 0x22, 0x33, 0x44, 0xAA, 0xBB, 0xCC, 0xDD]);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
pub fn unshuffle_bytes(src: &[u8], dst: &mut [u8], elem_size: usize) -> Result<()> {
    Codec::new().unshuffle_bytes(src, dst, elem_size)
}

#[test]
fn codec_identity_ignores_backend() {
    let auto = Codec::new();
    crate::tests::assert_same_codec(auto, Codec { simd: None });
}
