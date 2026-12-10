//! Byte-plane shuffle / unshuffle for `N`-byte elements (Blosc / Zarr `shuffle` style).
//!
//! *Shuffle* splits `N`-byte elements into `N` planes (plane `k` holds byte `k` of every
//! element); *unshuffle* interleaves them back. Element byte `k` is the `k`-th byte in memory.
//!
//! Lengths are checked exactly: every plane must have the same length `count`, and the
//! interleaved buffer must be exactly `count * N` bytes. A mismatch is reported as
//! [`Error::LengthMismatch`] before anything is written.
//!
//! `N` of 2, 4 and 8 dispatch at compile time to dedicated kernels: wasm `simd128` for
//! unshuffle and AVX2 / NEON for 4-byte shuffle; the remaining paths are portable scalar loops
//! that LLVM auto-vectorizes. Any other `N >= 1` uses a generic scalar loop; `N == 0` fails to
//! compile.
//!
//! # Examples
//! ```
//! use tiff_predictor::shuffle;
//!
//! let src = [1u8, 2, 3, 4, 5, 6];
//! let (mut p0, mut p1) = ([0u8; 3], [0u8; 3]);
//! shuffle::shuffle_planes(&src, [&mut p0, &mut p1])?;
//! assert_eq!((p0, p1), ([1, 3, 5], [2, 4, 6]));
//!
//! let mut back = [0u8; 6];
//! shuffle::unshuffle_planes([&p0, &p1], &mut back)?;
//! assert_eq!(back, src);
//! # Ok::<(), tiff_predictor::Error>(())
//! ```

use crate::rows::{SimdToken, shuffle2_msb_first, shuffle4_msb_first, shuffle8_msb_first};
use crate::{Error, Result};

/// Interleave two byte planes (`p0`, `p1`) of length `count` into `dst[..count * 2]`.
///
/// `count` is `min(p0.len(), p1.len(), dst.len() / 2)`.
#[inline]
fn unshuffle_planes_2(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    let count = p0.len().min(p1.len()).min(dst.len() / 2);
    #[cfg_attr(
        not(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(tiff_predictor_force_scalar)
        )),
        allow(unused_mut)
    )]
    let mut i = 0usize;

    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(tiff_predictor_force_scalar)
    ))]
    {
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
fn unshuffle_planes_4(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], dst: &mut [u8]) {
    let count = p0
        .len()
        .min(p1.len())
        .min(p2.len())
        .min(p3.len())
        .min(dst.len() / 4);
    #[cfg_attr(
        not(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(tiff_predictor_force_scalar)
        )),
        allow(unused_mut)
    )]
    let mut i = 0usize;

    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(tiff_predictor_force_scalar)
    ))]
    {
        use core::arch::wasm32::*;
        let p0_ptr = p0.as_ptr();
        let p1_ptr = p1.as_ptr();
        let p2_ptr = p2.as_ptr();
        let p3_ptr = p3.as_ptr();
        let d_ptr = dst.as_mut_ptr();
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
}

/// Interleave eight byte planes (`planes[0..8]`) of length `count` into `dst[..count * 8]`.
#[inline]
fn unshuffle_planes_8(planes: [&[u8]; 8], dst: &mut [u8]) {
    let mut count = dst.len() / 8;
    for p in &planes {
        count = count.min(p.len());
    }
    #[cfg_attr(
        not(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(tiff_predictor_force_scalar)
        )),
        allow(unused_mut)
    )]
    let mut i = 0usize;

    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(tiff_predictor_force_scalar)
    ))]
    {
        use core::arch::wasm32::*;
        let d_ptr = dst.as_mut_ptr();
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
}

/// Split two-byte elements of `src` into byte planes `p0` (byte 0) and `p1` (byte 1).
#[inline]
fn shuffle_planes_2(src: &[u8], p0: &mut [u8], p1: &mut [u8]) {
    shuffle2_msb_first(src, [p1, p0], SimdToken::detect());
}

/// Split four-byte elements of `src` into byte planes (`p0` = byte 0 ... `p3` = byte 3).
/// Uses AVX2 / NEON when available.
#[inline]
fn shuffle_planes_4(src: &[u8], p0: &mut [u8], p1: &mut [u8], p2: &mut [u8], p3: &mut [u8]) {
    shuffle4_msb_first(src, [p3, p2, p1, p0], SimdToken::detect());
}

/// Split eight-byte elements of `src` into byte planes (`p0` = byte 0 ... `p7` = byte 7).
/// Uses NEON when available.
#[inline]
fn shuffle_planes_8(src: &[u8], planes: [&mut [u8]; 8]) {
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    shuffle8_msb_first(src, [p7, p6, p5, p4, p3, p2, p1, p0], SimdToken::detect());
}

/// Check that every plane has the same length `count` and the interleaved buffer is exactly
/// `count * N` bytes.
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

/// Split the `N`-byte elements of `src` into `N` byte planes: `planes[k][i]` receives byte `k`
/// of element `i`.
///
/// # Errors
/// [`Error::LengthMismatch`] unless every plane has the same length and `src.len()` is exactly
/// `N` times that; nothing is written in that case.
///
/// # Examples
/// ```
/// use tiff_predictor::{shuffle, Error};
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
pub fn shuffle_planes<const N: usize>(src: &[u8], planes: [&mut [u8]; N]) -> Result<()> {
    let mut planes = planes;
    check_lengths(src.len(), planes.each_ref().map(|p| p.len()))?;
    match &mut planes[..] {
        [p0, p1] => shuffle_planes_2(src, p0, p1),
        [p0, p1, p2, p3] => shuffle_planes_4(src, p0, p1, p2, p3),
        [p0, p1, p2, p3, p4, p5, p6, p7] => {
            shuffle_planes_8(src, [p0, p1, p2, p3, p4, p5, p6, p7]);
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
/// `planes[k][i]`. The inverse of [`shuffle_planes`].
///
/// # Errors
/// [`Error::LengthMismatch`] unless every plane has the same length and `dst.len()` is exactly
/// `N` times that; nothing is written in that case.
///
/// # Examples
/// ```
/// use tiff_predictor::shuffle;
///
/// let planes: [&[u8]; 4] = [&[0x11, 0xAA], &[0x22, 0xBB], &[0x33, 0xCC], &[0x44, 0xDD]];
/// let mut dst = [0u8; 8];
/// shuffle::unshuffle_planes(planes, &mut dst)?;
/// assert_eq!(dst, [0x11, 0x22, 0x33, 0x44, 0xAA, 0xBB, 0xCC, 0xDD]);
/// # Ok::<(), tiff_predictor::Error>(())
/// ```
pub fn unshuffle_planes<const N: usize>(planes: [&[u8]; N], dst: &mut [u8]) -> Result<()> {
    check_lengths(dst.len(), planes.map(<[u8]>::len))?;
    match planes[..] {
        [p0, p1] => unshuffle_planes_2(p0, p1, dst),
        [p0, p1, p2, p3] => unshuffle_planes_4(p0, p1, p2, p3, dst),
        [p0, p1, p2, p3, p4, p5, p6, p7] => {
            unshuffle_planes_8([p0, p1, p2, p3, p4, p5, p6, p7], dst);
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
