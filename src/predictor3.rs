//! TIFF Predictor 3 (TIFF Technical Note 3): floating-point horizontal differencing.
//!
//! A Predictor-3 scanline is stored as `B` byte planes (most significant byte first), each
//! `width * samples_per_pixel` long, which are then horizontally differenced bytewise with a
//! stride of `samples_per_pixel`. Because the planes are always MSB-first, the encoded form is
//! independent of the file's byte order and typed decoding yields numeric values directly.
//!
//! # Sample types
//!
//! The typed entry points are generic over [`FloatSample`], which is implemented for `f32`,
//! `f64` and `u16` (IEEE binary16 bit patterns; use [`f16_to_f32`](crate::f16_to_f32) and
//! [`f32_to_f16_bits`](crate::f32_to_f16_bits) to convert). Every bit, including NaN payloads,
//! signed zeros and subnormals, round-trips exactly.
//!
//! # Whole-tile vs. row-wise streaming
//!
//! * Whole-tile: [`decode_to_planar`], [`decode_to_planar_in_place`], [`decode_chunky_into`], [`decode_chunky_in_place`],
//!   [`encode_from_planar`], [`encode_chunky_in_place`].
//! * Single-scanline: [`decode_row_to_planar`], [`decode_row_to_planar_in_place`],
//!   [`decode_row_chunky_in_place`], [`encode_row_from_planar`], [`encode_row_chunky_in_place`],
//!   plus [`RowCodec`] (width-polymorphic for `<T: FloatSample>`) and [`ChunkyRowCodec`] (bound
//!   to a fixed [`FloatWidth`] and [`ByteOrder`], matching [`predictor2::RowCodec`](crate::predictor2::RowCodec))
//!   to hoist scanline geometry and SIMD feature detection outside a streaming row loop. Decoding
//!   one scanline at a time lets callers run nodata checks, statistics, or slab scatter while the
//!   row is hot in L1 cache.
//!
//! # Buffer layout
//!
//! * **Encoded** bytes: the raw (decompressed) TIFF tile/strip (or single scanline).
//! * **Typed** whole-tile buffers are **band-planar**: with `pixels = width * height`, band `b`
//!   of pixel `(x, y)` lives at `dst[b * pixels + y * width + x]`. For single-band tiles this is
//!   ordinary row-major order.
//! * **Typed** single-row buffers are band-planar for one scanline (`height = 1`): band `b` of
//!   pixel `x` lives at `dst[b * width + x]` (total `width * samples_per_pixel` elements).
//! * [`decode_chunky_into`], [`decode_chunky_in_place`], [`decode_row_chunky_in_place`], [`encode_chunky_in_place`],
//!   [`encode_row_chunky_in_place`], and [`ChunkyRowCodec`] instead work on raw TIFF **chunky**
//!   bytes in the given [`ByteOrder`]: sample `b` of pixel `(x, y)` is the `B`-byte value at
//!   `(y * width + x) * samples_per_pixel + b`.
//!
//! Every buffer only needs to be *at least* as long as the layout requires; elements past that
//! prefix are left untouched.
//!
//! # Scratch memory
//!
//! [`decode_to_planar`], [`decode_row_to_planar`] (which leave their input intact),
//! [`decode_chunky_into`], [`decode_chunky_in_place`], [`decode_row_chunky_in_place`], [`encode_from_planar`],
//! [`encode_row_from_planar`], [`encode_chunky_in_place`], and [`encode_row_chunky_in_place`]
//! need one scanline of caller-supplied scratch, [`scratch_len`] bytes;
//! [`decode_to_planar_in_place`] and [`decode_row_to_planar_in_place`] consume their input
//! instead. The crate never allocates: reuse one scratch buffer across tiles and scanlines.
//! Bytes of `scratch` past the first scanline are left untouched. Every buffer, scratch included,
//! is validated before any work is done (even for zero-area layouts), so an error leaves all
//! outputs unmodified.
//!
//! # Performance
//!
//! Prefix-sum vectorizes strides 1, 3 and 4 (AVX2 / NEON / wasm128). Unshuffle vectorizes
//! single-band `f32`, `f64` and binary16 (`u16`) across AVX2 / NEON / wasm128, 3-band `f32`
//! on AVX2 / NEON, 4-band `f32` on NEON, and chunky byte unshuffle via AVX2 / NEON / wasm128 / L1-tiled
//! loops. Encoding vectorizes byte-plane shuffle (`f32` on AVX2 / NEON; `f16` and `f64` on NEON)
//! and horizontal differencing (AVX2 / NEON). All other shapes use scalar code with identical
//! results.
//!
//! # Examples
//! ```
//! use deltiff::{predictor3, FloatWidth, Layout};
//!
//! let layout = Layout::planar(4, 2)?;
//! let pixels = [1.5f32, -2.0, 0.0, 8.25, 3.0, 3.0, -0.0, 1e-3];
//! let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
//!
//! let mut tile = [0u8; 32];
//! predictor3::encode_from_planar(&pixels, layout, &mut tile, &mut scratch)?;
//! let mut out = [0f32; 8];
//! predictor3::decode_to_planar(&tile, layout, &mut out, &mut scratch)?;
//! assert_eq!(out, pixels);
//! # Ok::<(), deltiff::Error>(())
//! ```

use crate::error::check_len;
use crate::rows::{
    SimdToken, diff_bytes_from, prefix_sum_scalar, prefix_sum_stride1, prefix_sum_stride3,
    prefix_sum_stride4, shuffle2_msb_first, shuffle4_msb_first, shuffle8_msb_first,
    unshuffle_row_f32_stride1, unshuffle_row_f32_stride3, unshuffle_row_f32_stride4,
    unshuffle_row_f64_stride1, unshuffle_row_u16_stride1,
};
use crate::shuffle::{
    unshuffle_planes_2, unshuffle_planes_4, unshuffle_planes_8, unshuffle_planes_16,
};
use crate::{BufferRole, ByteOrder, FloatWidth, Layout, Result};

mod sealed {
    /// Proof of a call from inside the crate: the field is private to `predictor3`, so code
    /// outside the crate can see but never call the [`Sealed`] methods (they are reachable
    /// through any `T: FloatSample` bound).
    #[derive(Debug, Clone, Copy)]
    pub struct Token(pub(super) ());

    /// Byte conversions behind [`FloatSample`](super::FloatSample). Not nameable outside the
    /// crate, so the set of sample types is closed.
    pub trait Sealed: Copy {
        /// Read one sample from exactly `WIDTH` little-endian bytes.
        fn read_le_sample(bytes: &[u8], _: Token) -> Self;
        /// Write one sample as exactly `WIDTH` little-endian bytes.
        fn write_le_sample(self, out: &mut [u8], _: Token);
        /// `Some` for `f32`, which has dedicated vector decode kernels.
        fn as_f32_samples(dst: &mut [Self], _: Token) -> Option<&mut [f32]> {
            let _ = dst;
            None
        }
        /// `Some` for `u16` (binary16), which has a dedicated vector decode kernel.
        fn as_u16_samples(dst: &mut [Self], _: Token) -> Option<&mut [u16]> {
            let _ = dst;
            None
        }
        /// `Some` for `f64`, which has a dedicated vector decode kernel.
        fn as_f64_samples(dst: &mut [Self], _: Token) -> Option<&mut [f64]> {
            let _ = dst;
            None
        }
        /// Zero-copy view of `src` as little-endian bytes on little-endian targets.
        fn as_le_bytes(src: &[Self], _: Token) -> Option<&[u8]> {
            let _ = src;
            None
        }
    }
}

use sealed::Token;

const TOKEN: Token = Token(());

/// A floating-point sample type Predictor 3 can decode to and encode from.
///
/// Implemented for `f32`, `f64` and `u16` (IEEE binary16 bit patterns, since `f16` is not
/// stable at the crate's MSRV). This trait is sealed:
///
/// ```compile_fail
/// use deltiff::{predictor3::FloatSample, FloatWidth};
///
/// #[derive(Clone, Copy)]
/// struct Bf16(u16);
/// impl FloatSample for Bf16 {
///     const WIDTH: FloatWidth = FloatWidth::F16;
/// }
/// ```
pub trait FloatSample: Copy + sealed::Sealed {
    /// Encoded width of one sample.
    const WIDTH: FloatWidth;
}

impl sealed::Sealed for f32 {
    #[inline(always)]
    fn read_le_sample(bytes: &[u8], _: Token) -> Self {
        let mut b = [0u8; 4];
        b.copy_from_slice(bytes);
        f32::from_le_bytes(b)
    }
    #[inline(always)]
    fn write_le_sample(self, out: &mut [u8], _: Token) {
        out.copy_from_slice(&self.to_le_bytes());
    }
    #[inline(always)]
    fn as_f32_samples(dst: &mut [Self], _: Token) -> Option<&mut [f32]> {
        Some(dst)
    }
    #[inline(always)]
    fn as_le_bytes(src: &[Self], _: Token) -> Option<&[u8]> {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `f32` has no padding or uninitialized bytes and native byte order is LE.
            Some(unsafe {
                core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), core::mem::size_of_val(src))
            })
        }
        #[cfg(not(target_endian = "little"))]
        {
            let _ = src;
            None
        }
    }
}

impl FloatSample for f32 {
    const WIDTH: FloatWidth = FloatWidth::F32;
}

impl sealed::Sealed for f64 {
    #[inline(always)]
    fn read_le_sample(bytes: &[u8], _: Token) -> Self {
        let mut b = [0u8; 8];
        b.copy_from_slice(bytes);
        f64::from_le_bytes(b)
    }
    #[inline(always)]
    fn write_le_sample(self, out: &mut [u8], _: Token) {
        out.copy_from_slice(&self.to_le_bytes());
    }
    #[inline(always)]
    fn as_f64_samples(dst: &mut [Self], _: Token) -> Option<&mut [f64]> {
        Some(dst)
    }
    #[inline(always)]
    fn as_le_bytes(src: &[Self], _: Token) -> Option<&[u8]> {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `f64` has no padding or uninitialized bytes and native byte order is LE.
            Some(unsafe {
                core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), core::mem::size_of_val(src))
            })
        }
        #[cfg(not(target_endian = "little"))]
        {
            let _ = src;
            None
        }
    }
}

impl FloatSample for f64 {
    const WIDTH: FloatWidth = FloatWidth::F64;
}

impl sealed::Sealed for u16 {
    #[inline(always)]
    fn read_le_sample(bytes: &[u8], _: Token) -> Self {
        u16::from_le_bytes([bytes[0], bytes[1]])
    }
    #[inline(always)]
    fn write_le_sample(self, out: &mut [u8], _: Token) {
        out.copy_from_slice(&self.to_le_bytes());
    }
    #[inline(always)]
    fn as_u16_samples(dst: &mut [Self], _: Token) -> Option<&mut [u16]> {
        Some(dst)
    }
    #[inline(always)]
    fn as_le_bytes(src: &[Self], _: Token) -> Option<&[u8]> {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `u16` has no padding or uninitialized bytes and native byte order is LE.
            Some(unsafe {
                core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), core::mem::size_of_val(src))
            })
        }
        #[cfg(not(target_endian = "little"))]
        {
            let _ = src;
            None
        }
    }
}

impl FloatSample for u16 {
    const WIDTH: FloatWidth = FloatWidth::F16;
}

/// Number of scratch bytes [`decode_to_planar`], [`decode_row_to_planar`],
/// [`decode_chunky_into`], [`decode_chunky_in_place`], [`decode_row_chunky_in_place`], [`encode_from_planar`],
/// [`encode_row_from_planar`], [`encode_chunky_in_place`], and [`encode_row_chunky_in_place`]
/// need: one scanline, `width * samples_per_pixel * width.bytes()`.
///
/// This is required even when `height == 0`, so a buffer sized by `scratch_len` is valid for
/// every layout of the same width and band count.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, FloatWidth, Layout};
///
/// let layout = Layout::new(256, 256, 3)?;
/// assert_eq!(predictor3::scratch_len(layout, FloatWidth::F32), 256 * 3 * 4);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
#[must_use]
pub const fn scratch_len(layout: Layout, width: FloatWidth) -> usize {
    layout.samples_per_row() * width.bytes()
}

/// Validate a caller-supplied scratch buffer and narrow it to exactly one scanline.
#[inline]
fn take_row_scratch(scratch: &mut [u8], row_bytes: usize) -> Result<&mut [u8]> {
    check_len(BufferRole::Scratch, row_bytes, scratch.len())?;
    Ok(&mut scratch[..row_bytes])
}

/// Source of mutable scanlines: either the caller's buffer, or per-row scratch copies.
///
/// Every row is `row_bytes` long; construction validates the scratch length once, so
/// [`Rows::row`] cannot fail.
struct Rows<'a> {
    row_bytes: usize,
    kind: RowsKind<'a>,
}

enum RowsKind<'a> {
    InPlace(&'a mut [u8]),
    Copy {
        src: &'a [u8],
        scratch: &'a mut [u8],
    },
}

impl<'a> Rows<'a> {
    fn in_place(buf: &'a mut [u8], row_bytes: usize) -> Self {
        Rows {
            row_bytes,
            kind: RowsKind::InPlace(buf),
        }
    }

    /// Validates that `scratch` holds at least `row_bytes` bytes and narrows it to exactly one
    /// scanline.
    fn copying(src: &'a [u8], scratch: &'a mut [u8], row_bytes: usize) -> Result<Self> {
        let scratch = take_row_scratch(scratch, row_bytes)?;
        Ok(Rows {
            row_bytes,
            kind: RowsKind::Copy { src, scratch },
        })
    }

    #[inline(always)]
    fn row(&mut self, y: usize) -> &mut [u8] {
        let n = self.row_bytes;
        match &mut self.kind {
            RowsKind::InPlace(buf) => &mut buf[y * n..(y + 1) * n],
            RowsKind::Copy { src, scratch } => {
                scratch.copy_from_slice(&src[y * n..(y + 1) * n]);
                scratch
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Core single-row kernels (shared by whole-tile and row-wise APIs)
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn prefix_sum_bytes(row: &mut [u8], stride: usize, simd: Option<SimdToken>) {
    match stride {
        1 => prefix_sum_stride1(row, simd),
        3 => prefix_sum_stride3(row, simd),
        4 => prefix_sum_stride4(row, simd),
        s => prefix_sum_scalar(row, s),
    }
}

/// Scalar gather of one decoded scanline into a band-planar destination with `band_stride`
/// elements between consecutive bands.
#[inline]
fn scatter_row_strided<const B: usize, T: FloatSample>(
    row: &[u8],
    w: usize,
    spp: usize,
    spr: usize,
    band_stride: usize,
    dst: &mut [T],
) {
    for x in 0..w {
        for b in 0..spp {
            let idx = x * spp + b;
            let bytes: [u8; B] = core::array::from_fn(|k| row[(B - 1 - k) * spr + idx]);
            dst[b * band_stride + x] = T::read_le_sample(&bytes, TOKEN);
        }
    }
}

/// Decode one mutable Predictor-3 scanline (`row.len() == spr * B`) into a band-planar
/// destination whose band `b` starts at `dst[b * band_stride .. b * band_stride + w]`.
#[inline]
fn decode_row_in_place_strided<T: FloatSample>(
    row: &mut [u8],
    w: usize,
    spp: usize,
    spr: usize,
    band_stride: usize,
    dst: &mut [T],
    simd: Option<SimdToken>,
) {
    prefix_sum_bytes(row, spp, simd);
    if let Some(dst) = T::as_f32_samples(dst, TOKEN) {
        let planes = [
            &row[..spr],
            &row[spr..2 * spr],
            &row[2 * spr..3 * spr],
            &row[3 * spr..4 * spr],
        ];
        match spp {
            1 => unshuffle_row_f32_stride1(planes, &mut dst[..w], simd),
            3 => {
                let (d0, rest) = dst.split_at_mut(band_stride);
                let (d1, d2) = rest.split_at_mut(band_stride);
                unshuffle_row_f32_stride3(planes, [&mut d0[..w], &mut d1[..w], &mut d2[..w]], simd);
            }
            4 => {
                let (d0, rest) = dst.split_at_mut(band_stride);
                let (d1, rest) = rest.split_at_mut(band_stride);
                let (d2, d3) = rest.split_at_mut(band_stride);
                unshuffle_row_f32_stride4(
                    planes,
                    [&mut d0[..w], &mut d1[..w], &mut d2[..w], &mut d3[..w]],
                    simd,
                );
            }
            _ => scatter_row_strided::<4, f32>(row, w, spp, spr, band_stride, dst),
        }
        return;
    }
    if spp == 1 {
        if let Some(dst) = T::as_u16_samples(dst, TOKEN) {
            let planes = [&row[..spr], &row[spr..2 * spr]];
            unshuffle_row_u16_stride1(planes, &mut dst[..w], simd);
            return;
        }
        if let Some(dst) = T::as_f64_samples(dst, TOKEN) {
            let planes = [
                &row[..spr],
                &row[spr..2 * spr],
                &row[2 * spr..3 * spr],
                &row[3 * spr..4 * spr],
                &row[4 * spr..5 * spr],
                &row[5 * spr..6 * spr],
                &row[6 * spr..7 * spr],
                &row[7 * spr..8 * spr],
            ];
            unshuffle_row_f64_stride1(planes, &mut dst[..w], simd);
            return;
        }
    }
    match T::WIDTH {
        FloatWidth::F16 => scatter_row_strided::<2, T>(row, w, spp, spr, band_stride, dst),
        FloatWidth::F32 => scatter_row_strided::<4, T>(row, w, spp, spr, band_stride, dst),
        FloatWidth::F64 => scatter_row_strided::<8, T>(row, w, spp, spr, band_stride, dst),
        FloatWidth::CF64 => scatter_row_strided::<16, T>(row, w, spp, spr, band_stride, dst),
    }
}

// Flip only the low three bits so each f64 reverses without exchanging real and imaginary.
#[inline]
fn cf64_byte_index(k: usize, order: ByteOrder) -> usize {
    match order {
        ByteOrder::Little => k ^ 7,
        ByteOrder::Big => k,
    }
}

/// Shuffle one chunky row `src_chunky` (in `order`) into MSB-first byte planes in `scratch`.
#[inline(always)]
fn shuffle_to_scratch<const B: usize>(
    src_chunky: &[u8],
    scratch: &mut [u8],
    order: ByteOrder,
    simd: Option<SimdToken>,
) {
    let spr = src_chunky.len() / B;
    match B {
        2 => {
            let (a, b) = scratch.split_at_mut(spr);
            let planes = match order {
                ByteOrder::Little => [a, b],
                ByteOrder::Big => [b, a],
            };
            shuffle2_msb_first(src_chunky, planes, simd);
        }
        4 => {
            let (a, rest) = scratch.split_at_mut(spr);
            let (b, rest) = rest.split_at_mut(spr);
            let (c, d) = rest.split_at_mut(spr);
            let planes = match order {
                ByteOrder::Little => [a, b, c, d],
                ByteOrder::Big => [d, c, b, a],
            };
            shuffle4_msb_first(src_chunky, planes, simd);
        }
        8 => {
            let (p0, rest) = scratch.split_at_mut(spr);
            let (p1, rest) = rest.split_at_mut(spr);
            let (p2, rest) = rest.split_at_mut(spr);
            let (p3, rest) = rest.split_at_mut(spr);
            let (p4, rest) = rest.split_at_mut(spr);
            let (p5, rest) = rest.split_at_mut(spr);
            let (p6, p7) = rest.split_at_mut(spr);
            let planes = match order {
                ByteOrder::Little => [p0, p1, p2, p3, p4, p5, p6, p7],
                ByteOrder::Big => [p7, p6, p5, p4, p3, p2, p1, p0],
            };
            shuffle8_msb_first(src_chunky, planes, simd);
        }
        16 => {
            for (i, sample) in src_chunky.as_chunks::<16>().0.iter().enumerate() {
                for k in 0..16 {
                    scratch[k * spr + i] = sample[cf64_byte_index(k, order)];
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Shuffle one little-endian chunky row `src_chunky` into MSB-first planes in `scratch`, then
/// difference the planes into `dst`. `src_chunky` and `dst` may be separate slices.
#[inline]
fn encode_row_from_chunky<const B: usize>(
    src_chunky: &[u8],
    dst: &mut [u8],
    scratch: &mut [u8],
    spp: usize,
    simd: Option<SimdToken>,
) {
    shuffle_to_scratch::<B>(src_chunky, scratch, ByteOrder::Little, simd);
    diff_bytes_from(scratch, dst, spp, simd);
}

/// Shuffle one chunky row (in `order`) in place into Predictor-3 bytes via `scratch`.
#[inline]
fn encode_row_chunky<const B: usize>(
    row: &mut [u8],
    scratch: &mut [u8],
    spp: usize,
    order: ByteOrder,
    simd: Option<SimdToken>,
) {
    shuffle_to_scratch::<B>(row, scratch, order, simd);
    diff_bytes_from(scratch, row, spp, simd);
}

/// Decode one Predictor-3 scanline in place into chunky bytes in `order` via `scratch`.
#[inline]
fn decode_row_chunky<const B: usize>(
    row: &mut [u8],
    scratch: &mut [u8],
    spp: usize,
    order: ByteOrder,
    simd: Option<SimdToken>,
) {
    scratch.copy_from_slice(row);
    decode_chunky_from_scratch::<B>(row, scratch, spp, order, simd);
}

// The prefix sum spans plane boundaries and resets only at the start of a row.
#[inline]
fn decode_chunky_from_scratch<const B: usize>(
    row: &mut [u8],
    scratch: &mut [u8],
    spp: usize,
    order: ByteOrder,
    simd: Option<SimdToken>,
) {
    prefix_sum_bytes(scratch, spp, simd);
    let spr = row.len() / B;
    match B {
        2 => {
            let (p0, p1) = scratch.split_at(spr);
            match order {
                ByteOrder::Little => unshuffle_planes_2(p1, p0, row, simd),
                ByteOrder::Big => unshuffle_planes_2(p0, p1, row, simd),
            }
        }
        4 => {
            let (p0, rest) = scratch.split_at(spr);
            let (p1, rest) = rest.split_at(spr);
            let (p2, p3) = rest.split_at(spr);
            match order {
                ByteOrder::Little => unshuffle_planes_4(p3, p2, p1, p0, row, simd),
                ByteOrder::Big => unshuffle_planes_4(p0, p1, p2, p3, row, simd),
            }
        }
        8 => {
            let planes: [&[u8]; 8] = match order {
                ByteOrder::Little => {
                    core::array::from_fn(|k| &scratch[(7 - k) * spr..(8 - k) * spr])
                }
                ByteOrder::Big => core::array::from_fn(|k| &scratch[k * spr..(k + 1) * spr]),
            };
            unshuffle_planes_8(planes, row, simd);
        }
        16 => {
            let planes = core::array::from_fn(|k| {
                let p = cf64_byte_index(k, order);
                &scratch[p * spr..(p + 1) * spr]
            });
            unshuffle_planes_16(planes, row);
        }
        _ => unreachable!(),
    }
}

/// Encode one band-planar scanline (`src[b * band_stride + x]`) into Predictor-3 bytes `dst`.
#[inline]
fn encode_row_from_planar_strided<const B: usize, T: FloatSample>(
    src: &[T],
    w: usize,
    spp: usize,
    band_stride: usize,
    dst: &mut [u8],
    scratch: &mut [u8],
    simd: Option<SimdToken>,
) {
    if spp == 1
        && let Some(le_bytes) = T::as_le_bytes(&src[..w], TOKEN)
    {
        encode_row_from_chunky::<B>(le_bytes, dst, scratch, 1, simd);
        return;
    }
    for x in 0..w {
        for b in 0..spp {
            let off = (x * spp + b) * B;
            src[b * band_stride + x].write_le_sample(&mut dst[off..off + B], TOKEN);
        }
    }
    encode_row_chunky::<B>(dst, scratch, spp, ByteOrder::Little, simd);
}

// ---------------------------------------------------------------------------
// Hoisted RowCodec and ChunkyRowCodec (row-wise streaming API)
// ---------------------------------------------------------------------------

/// Pre-validated, SIMD-dispatched Predictor 3 scanline codec.
///
/// Constructing a `RowCodec` resolves SIMD feature detection and caches scanline geometry once,
/// so per-row calls in a streaming decode or encode loop avoid repeated feature detection.
/// `RowCodec` is a lightweight `Copy` value with no heap allocations.
///
/// Unlike [`predictor2::RowCodec`](crate::predictor2::RowCodec), `predictor3::RowCodec` is
/// intentionally width-polymorphic so its typed planar methods can be generic over
/// `T: FloatSample` (`f32`, `f64`, or `u16` binary16) without repeating the width at
/// construction. Use [`Self::row_bytes_for::<T>`] / [`Self::scratch_len_for::<T>`] with typed
/// callers, or [`ChunkyRowCodec`] when streaming raw chunky bytes of a fixed [`FloatWidth`] and
/// [`ByteOrder`].
///
/// # Examples
/// ```
/// use deltiff::{predictor3, FloatWidth, Layout};
///
/// let layout = Layout::planar(4, 2)?;
/// let codec = predictor3::RowCodec::new(layout);
/// let mut scratch = vec![0u8; codec.scratch_len_for::<f32>()];
/// let pixels = [1.0f32, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
/// let mut tile = vec![0u8; layout.float_byte_len(FloatWidth::F32)];
/// predictor3::encode_from_planar(&pixels, layout, &mut tile, &mut scratch)?;
///
/// // Stream one scanline at a time in L1 cache:
/// let mut row_out = [0f32; 4];
/// let mut sum = 0.0f32;
/// for row_bytes in tile.chunks_exact(codec.row_bytes_for::<f32>()) {
///     codec.decode_row_to_planar(row_bytes, &mut row_out, &mut scratch)?;
///     sum += row_out.iter().sum::<f32>();
/// }
/// assert_eq!(sum, 0.0);
/// # Ok::<(), deltiff::Error>(())
/// ```
///
/// Equality and hashing ignore the detected SIMD backend.
#[derive(Debug, Clone, Copy)]
pub struct RowCodec {
    width: usize,
    spp: usize,
    spr: usize,
    simd: Option<SimdToken>,
}

impl RowCodec {
    fn config(&self) -> (usize, usize, usize) {
        (self.width, self.spp, self.spr)
    }
}

impl PartialEq for RowCodec {
    fn eq(&self, other: &Self) -> bool {
        self.config() == other.config()
    }
}

impl Eq for RowCodec {}

impl core::hash::Hash for RowCodec {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        core::hash::Hash::hash(&self.config(), state)
    }
}

impl RowCodec {
    /// Create a Predictor 3 scanline codec for `layout`.
    ///
    /// Only `layout.width()` and `layout.samples_per_pixel()` are used; `layout.height()` is
    /// ignored.
    #[inline]
    #[must_use]
    pub fn new(layout: Layout) -> Self {
        Self {
            width: layout.width(),
            spp: layout.samples_per_pixel(),
            spr: layout.samples_per_row(),
            simd: SimdToken::detect(),
        }
    }

    /// Pixels per scanline.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Interleaved samples per pixel (bands).
    #[inline]
    #[must_use]
    pub const fn samples_per_pixel(&self) -> usize {
        self.spp
    }

    /// Total samples per scanline (`width * samples_per_pixel`).
    #[inline]
    #[must_use]
    pub const fn samples_per_row(&self) -> usize {
        self.spr
    }

    /// Encoded bytes per scanline for `width`-byte floating-point samples.
    #[inline]
    #[must_use]
    pub const fn row_bytes(&self, width: FloatWidth) -> usize {
        self.spr * width.bytes()
    }

    /// Encoded bytes per scanline for typed sample `T`.
    #[inline]
    #[must_use]
    pub const fn row_bytes_for<T: FloatSample>(&self) -> usize {
        self.row_bytes(T::WIDTH)
    }

    /// Scratch bytes required by [`Self::decode_row_to_planar`], [`Self::decode_row_chunky_in_place`],
    /// [`Self::encode_row_from_planar`], and [`Self::encode_row_chunky_in_place`].
    #[inline]
    #[must_use]
    pub const fn scratch_len(&self, width: FloatWidth) -> usize {
        self.row_bytes(width)
    }

    /// Scratch bytes required for typed sample `T`.
    #[inline]
    #[must_use]
    pub const fn scratch_len_for<T: FloatSample>(&self) -> usize {
        self.scratch_len(T::WIDTH)
    }

    /// Decode one Predictor-3 scanline into band-planar `dst`, leaving `src` intact.
    ///
    /// `src` must hold at least [`Self::row_bytes_for::<T>`] bytes, `dst` at least
    /// [`Self::samples_per_row`] elements (laid out as `dst[band * width + x]`), and `scratch`
    /// at least [`Self::scratch_len_for::<T>`] bytes. Trailing elements are left untouched.
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `src`, `dst` or `scratch` is
    /// too short; nothing is written in that case.
    #[inline]
    pub fn decode_row_to_planar<T: FloatSample>(
        &self,
        src: &[u8],
        dst: &mut [T],
        scratch: &mut [u8],
    ) -> Result<()> {
        let row_bytes = self.row_bytes(T::WIDTH);
        check_len(BufferRole::Input, row_bytes, src.len())?;
        check_len(BufferRole::Output, self.spr, dst.len())?;
        let scratch = take_row_scratch(scratch, row_bytes)?;
        if self.spr > 0 {
            scratch.copy_from_slice(&src[..row_bytes]);
            decode_row_in_place_strided(
                scratch,
                self.width,
                self.spp,
                self.spr,
                self.width,
                &mut dst[..self.spr],
                self.simd,
            );
        }
        Ok(())
    }

    /// Like [`Self::decode_row_to_planar`], but uses `buf` as the working space: its first
    /// [`Self::row_bytes_for::<T>`] bytes are overwritten (trailing bytes are left untouched).
    /// Needs no scratch buffer.
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` or `dst` is too short;
    /// nothing is written in that case.
    #[inline]
    pub fn decode_row_to_planar_in_place<T: FloatSample>(
        &self,
        buf: &mut [u8],
        dst: &mut [T],
    ) -> Result<()> {
        let row_bytes = self.row_bytes(T::WIDTH);
        check_len(BufferRole::Input, row_bytes, buf.len())?;
        check_len(BufferRole::Output, self.spr, dst.len())?;
        if self.spr > 0 {
            decode_row_in_place_strided(
                &mut buf[..row_bytes],
                self.width,
                self.spp,
                self.spr,
                self.width,
                &mut dst[..self.spr],
                self.simd,
            );
        }
        Ok(())
    }

    /// Undo Predictor 3 in place on one scanline, yielding raw **chunky** bytes in `order`.
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` or `scratch` is too
    /// short; `buf` is left unmodified in that case.
    #[inline]
    pub fn decode_row_chunky_in_place(
        &self,
        buf: &mut [u8],
        width: FloatWidth,
        order: ByteOrder,
        scratch: &mut [u8],
    ) -> Result<()> {
        let row_bytes = self.row_bytes(width);
        check_len(BufferRole::InPlace, row_bytes, buf.len())?;
        let scratch = take_row_scratch(scratch, row_bytes)?;
        if self.spr > 0 {
            let row = &mut buf[..row_bytes];
            match width {
                FloatWidth::F16 => decode_row_chunky::<2>(row, scratch, self.spp, order, self.simd),
                FloatWidth::F32 => decode_row_chunky::<4>(row, scratch, self.spp, order, self.simd),
                FloatWidth::F64 => decode_row_chunky::<8>(row, scratch, self.spp, order, self.simd),
                FloatWidth::CF64 => {
                    decode_row_chunky::<16>(row, scratch, self.spp, order, self.simd)
                }
            }
        }
        Ok(())
    }

    /// Encode one band-planar typed scanline (`src[band * width + x]`) into Predictor-3 bytes
    /// `dst`; the inverse of [`Self::decode_row_to_planar`].
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `src`, `dst` or `scratch` is
    /// too short; nothing is written in that case.
    #[inline]
    pub fn encode_row_from_planar<T: FloatSample>(
        &self,
        src: &[T],
        dst: &mut [u8],
        scratch: &mut [u8],
    ) -> Result<()> {
        let row_bytes = self.row_bytes(T::WIDTH);
        check_len(BufferRole::Input, self.spr, src.len())?;
        check_len(BufferRole::Output, row_bytes, dst.len())?;
        let scratch = take_row_scratch(scratch, row_bytes)?;
        if self.spr > 0 {
            let dst_row = &mut dst[..row_bytes];
            match T::WIDTH {
                FloatWidth::F16 => encode_row_from_planar_strided::<2, T>(
                    src, self.width, self.spp, self.width, dst_row, scratch, self.simd,
                ),
                FloatWidth::F32 => encode_row_from_planar_strided::<4, T>(
                    src, self.width, self.spp, self.width, dst_row, scratch, self.simd,
                ),
                FloatWidth::F64 => encode_row_from_planar_strided::<8, T>(
                    src, self.width, self.spp, self.width, dst_row, scratch, self.simd,
                ),
                FloatWidth::CF64 => encode_row_from_planar_strided::<16, T>(
                    src, self.width, self.spp, self.width, dst_row, scratch, self.simd,
                ),
            }
        }
        Ok(())
    }

    /// Apply Predictor 3 in place to one **chunky** scanline of `width`-byte floating-point
    /// samples in `order`.
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` or `scratch` is too
    /// short; `buf` is left unmodified in that case.
    #[inline]
    pub fn encode_row_chunky_in_place(
        &self,
        buf: &mut [u8],
        width: FloatWidth,
        order: ByteOrder,
        scratch: &mut [u8],
    ) -> Result<()> {
        let row_bytes = self.row_bytes(width);
        check_len(BufferRole::InPlace, row_bytes, buf.len())?;
        let scratch = take_row_scratch(scratch, row_bytes)?;
        if self.spr > 0 {
            let row = &mut buf[..row_bytes];
            match width {
                FloatWidth::F16 => encode_row_chunky::<2>(row, scratch, self.spp, order, self.simd),
                FloatWidth::F32 => encode_row_chunky::<4>(row, scratch, self.spp, order, self.simd),
                FloatWidth::F64 => encode_row_chunky::<8>(row, scratch, self.spp, order, self.simd),
                FloatWidth::CF64 => {
                    encode_row_chunky::<16>(row, scratch, self.spp, order, self.simd)
                }
            }
        }
        Ok(())
    }
}

/// Pre-validated, SIMD-dispatched Predictor 3 scanline codec bound to a fixed [`FloatWidth`] and
/// [`ByteOrder`] for streaming raw chunky byte scanlines.
///
/// Mirrors [`predictor2::RowCodec`](crate::predictor2::RowCodec): `row_bytes()` and
/// `scratch_len()` take zero arguments, and per-row encode/decode calls take only the row buffer
/// and scratch slice.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, ByteOrder, FloatWidth, Layout};
///
/// let layout = Layout::planar(2, 2)?;
/// let codec = predictor3::ChunkyRowCodec::new(layout, FloatWidth::F32, ByteOrder::Little);
/// let mut scratch = vec![0u8; codec.scratch_len()];
/// let orig: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
///     .iter()
///     .flat_map(|v| v.to_le_bytes())
///     .collect();
/// let mut tile = orig.clone();
/// for row in tile.chunks_exact_mut(codec.row_bytes()) {
///     codec.encode_row_in_place(row, &mut scratch)?;
/// }
/// for row in tile.chunks_exact_mut(codec.row_bytes()) {
///     codec.decode_row_in_place(row, &mut scratch)?;
/// }
/// assert_eq!(tile, orig);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkyRowCodec {
    inner: RowCodec,
    row_bytes: usize,
    width: FloatWidth,
    order: ByteOrder,
}

impl ChunkyRowCodec {
    /// Create a chunky Predictor 3 scanline codec for `layout`, `width`, and `order`.
    ///
    /// Only `layout.width()` and `layout.samples_per_pixel()` are used; `layout.height()` is
    /// ignored.
    #[inline]
    #[must_use]
    pub fn new(layout: Layout, width: FloatWidth, order: ByteOrder) -> Self {
        let inner = RowCodec::new(layout);
        Self {
            row_bytes: inner.row_bytes(width),
            inner,
            width,
            order,
        }
    }

    /// Pixels per scanline.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> usize {
        self.inner.width()
    }

    /// Interleaved samples per pixel (bands).
    #[inline]
    #[must_use]
    pub const fn samples_per_pixel(&self) -> usize {
        self.inner.samples_per_pixel()
    }

    /// Total samples per scanline (`width * samples_per_pixel`).
    #[inline]
    #[must_use]
    pub const fn samples_per_row(&self) -> usize {
        self.inner.samples_per_row()
    }

    /// Floating-point sample width.
    #[inline]
    #[must_use]
    pub const fn float_width(&self) -> FloatWidth {
        self.width
    }

    /// Byte order of the decoded chunky samples.
    #[inline]
    #[must_use]
    pub const fn byte_order(&self) -> ByteOrder {
        self.order
    }

    /// Bytes in one scanline: `width * samples_per_pixel * float_width.bytes()`.
    #[inline]
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Scratch bytes required by all encode and decode methods on this codec.
    #[inline]
    #[must_use]
    pub const fn scratch_len(&self) -> usize {
        self.row_bytes
    }

    /// Decode one immutable Predictor 3 scanline directly into chunky bytes in
    /// [`Self::byte_order`]. Only the first [`Self::row_bytes`] bytes of each buffer are used.
    ///
    /// # Errors
    /// Returns [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) before writing
    /// anything if any buffer is shorter than one scanline.
    #[inline]
    pub fn decode_row_into(&self, src: &[u8], dst: &mut [u8], scratch: &mut [u8]) -> Result<()> {
        self.decode_rows_into(src, dst, scratch, self.row_bytes)
    }

    fn decode_rows_into(
        &self,
        src: &[u8],
        dst: &mut [u8],
        scratch: &mut [u8],
        len: usize,
    ) -> Result<()> {
        check_len(BufferRole::Input, len, src.len())?;
        check_len(BufferRole::Output, len, dst.len())?;
        let scratch = take_row_scratch(scratch, self.row_bytes)?;
        if len == 0 {
            return Ok(());
        }
        let rows = src[..len]
            .chunks_exact(self.row_bytes)
            .zip(dst[..len].chunks_exact_mut(self.row_bytes));
        match self.width {
            FloatWidth::F16 => self.decode_rows::<2>(rows, scratch),
            FloatWidth::F32 => self.decode_rows::<4>(rows, scratch),
            FloatWidth::F64 => self.decode_rows::<8>(rows, scratch),
            FloatWidth::CF64 => self.decode_rows::<16>(rows, scratch),
        }
        Ok(())
    }

    fn decode_rows<'a, const B: usize>(
        &self,
        rows: impl Iterator<Item = (&'a [u8], &'a mut [u8])>,
        scratch: &mut [u8],
    ) {
        for (src, dst) in rows {
            scratch.copy_from_slice(src);
            decode_chunky_from_scratch::<B>(
                dst,
                scratch,
                self.inner.spp,
                self.order,
                self.inner.simd,
            );
        }
    }

    /// Undo Predictor 3 in place on one scanline, yielding raw chunky bytes in `self.byte_order()`.
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `row` or `scratch` is too
    /// short; `row` is left unmodified in that case.
    #[inline]
    pub fn decode_row_in_place(&self, row: &mut [u8], scratch: &mut [u8]) -> Result<()> {
        self.inner
            .decode_row_chunky_in_place(row, self.width, self.order, scratch)
    }

    /// Apply Predictor 3 in place to one chunky scanline in `self.byte_order()`.
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `row` or `scratch` is too
    /// short; `row` is left unmodified in that case.
    #[inline]
    pub fn encode_row_in_place(&self, row: &mut [u8], scratch: &mut [u8]) -> Result<()> {
        self.inner
            .encode_row_chunky_in_place(row, self.width, self.order, scratch)
    }
}

// ---------------------------------------------------------------------------
// Single-row free functions
// ---------------------------------------------------------------------------

/// Decode one Predictor-3 scanline into band-planar `dst`, leaving `src` intact.
///
/// `src` must hold at least [`layout.float_row_bytes(T::WIDTH)`](Layout::float_row_bytes) bytes,
/// `dst` at least [`layout.samples_per_row()`](Layout::samples_per_row) elements (band `b` at
/// `dst[b * width + x]`), and `scratch` at least [`scratch_len`]`(layout, T::WIDTH)` bytes.
/// Only `layout.width()` and `layout.samples_per_pixel()` are used (`layout.height()` is
/// ignored).
///
/// For decoding many scanlines in a loop, prefer [`RowCodec`] to hoist SIMD feature detection.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `src`, `dst` or `scratch` is too
/// short; nothing is written in that case.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, Layout};
///
/// let layout = Layout::row(2, 1)?;
/// let row = [0x3F, 0x01, 0x40, 0x80, 0, 0, 0, 0];
/// let mut scratch = [0u8; 8];
/// let mut out = [0f32; 2];
/// predictor3::decode_row_to_planar(&row, layout, &mut out, &mut scratch)?;
/// assert_eq!(out, [1.0, 2.0]);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
pub fn decode_row_to_planar<T: FloatSample>(
    src: &[u8],
    layout: Layout,
    dst: &mut [T],
    scratch: &mut [u8],
) -> Result<()> {
    RowCodec::new(layout).decode_row_to_planar(src, dst, scratch)
}

/// Like [`decode_row_to_planar`], but uses `buf` as the working space (destroying its first
/// scanline of bytes, leaving trailing bytes untouched). Needs no scratch.
///
/// For decoding many scanlines in a loop, prefer [`RowCodec`] to hoist SIMD feature detection.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` or `dst` is too short;
/// nothing is written in that case.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, Layout};
///
/// let layout = Layout::row(2, 1)?;
/// let mut row = [0x3F, 0x01, 0x40, 0x80, 0, 0, 0, 0];
/// let mut out = [0f32; 2];
/// predictor3::decode_row_to_planar_in_place(&mut row, layout, &mut out)?;
/// assert_eq!(out, [1.0, 2.0]);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
pub fn decode_row_to_planar_in_place<T: FloatSample>(
    buf: &mut [u8],
    layout: Layout,
    dst: &mut [T],
) -> Result<()> {
    RowCodec::new(layout).decode_row_to_planar_in_place(buf, dst)
}

/// Undo Predictor 3 in place on one scanline, yielding raw **chunky** bytes in `order`.
///
/// Only `layout.width()` and `layout.samples_per_pixel()` are used (`layout.height()` is
/// ignored). For decoding many scanlines in a loop, prefer [`ChunkyRowCodec`].
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` or `scratch` is too short;
/// `buf` is left unmodified in that case.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, ByteOrder, FloatWidth, Layout};
///
/// let layout = Layout::row(2, 1)?;
/// let mut row = [0x3F, 0x01, 0x40, 0x80, 0, 0, 0, 0];
/// let mut scratch = [0u8; 8];
/// predictor3::decode_row_chunky_in_place(
///     &mut row,
///     layout,
///     FloatWidth::F32,
///     ByteOrder::Little,
///     &mut scratch,
/// )?;
/// let expected: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
/// assert_eq!(row.as_slice(), expected.as_slice());
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
pub fn decode_row_chunky_in_place(
    buf: &mut [u8],
    layout: Layout,
    width: FloatWidth,
    order: ByteOrder,
    scratch: &mut [u8],
) -> Result<()> {
    RowCodec::new(layout).decode_row_chunky_in_place(buf, width, order, scratch)
}

/// Encode one band-planar typed scanline (`src[band * width + x]`) into Predictor-3 bytes
/// `dst`; the inverse of [`decode_row_to_planar`].
///
/// Only `layout.width()` and `layout.samples_per_pixel()` are used (`layout.height()` is
/// ignored). For encoding many scanlines in a loop, prefer [`RowCodec`].
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `src`, `dst` or `scratch` is too
/// short; nothing is written in that case.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, Layout};
///
/// let layout = Layout::row(2, 1)?;
/// let mut row = [0u8; 8];
/// let mut scratch = [0u8; 8];
/// predictor3::encode_row_from_planar(&[1.0f32, 2.0], layout, &mut row, &mut scratch)?;
/// assert_eq!(row, [0x3F, 0x01, 0x40, 0x80, 0, 0, 0, 0]);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
pub fn encode_row_from_planar<T: FloatSample>(
    src: &[T],
    layout: Layout,
    dst: &mut [u8],
    scratch: &mut [u8],
) -> Result<()> {
    RowCodec::new(layout).encode_row_from_planar(src, dst, scratch)
}

/// Apply Predictor 3 in place to one **chunky** scanline of `width`-byte floating-point samples
/// in `order`; the inverse of [`decode_row_chunky_in_place`].
///
/// Only `layout.width()` and `layout.samples_per_pixel()` are used (`layout.height()` is
/// ignored). For encoding many scanlines in a loop, prefer [`ChunkyRowCodec`].
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` or `scratch` is too short;
/// `buf` is left unmodified in that case.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, ByteOrder, FloatWidth, Layout};
///
/// let layout = Layout::row(2, 1)?;
/// let mut row: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
/// let mut scratch = [0u8; 8];
/// predictor3::encode_row_chunky_in_place(
///     &mut row,
///     layout,
///     FloatWidth::F32,
///     ByteOrder::Little,
///     &mut scratch,
/// )?;
/// assert_eq!(row, [0x3F, 0x01, 0x40, 0x80, 0, 0, 0, 0]);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
pub fn encode_row_chunky_in_place(
    buf: &mut [u8],
    layout: Layout,
    width: FloatWidth,
    order: ByteOrder,
    scratch: &mut [u8],
) -> Result<()> {
    RowCodec::new(layout).encode_row_chunky_in_place(buf, width, order, scratch)
}

// ---------------------------------------------------------------------------
// Whole-tile decode
// ---------------------------------------------------------------------------

/// Decode every row of a validated, non-empty layout using the shared single-row kernel.
fn decode_rows<T: FloatSample>(mut rows: Rows<'_>, l: Layout, dst: &mut [T]) {
    let simd = SimdToken::detect();
    let (w, spp, spr, pixels) = (
        l.width(),
        l.samples_per_pixel(),
        l.samples_per_row(),
        l.pixels(),
    );
    for y in 0..l.height() {
        let row = rows.row(y);
        decode_row_in_place_strided(row, w, spp, spr, pixels, &mut dst[y * w..], simd);
    }
}

/// Validate the encoded and typed buffer lengths; returns the scanline length in bytes.
fn check_decode<T: FloatSample>(src_len: usize, l: Layout, dst_len: usize) -> Result<usize> {
    check_len(BufferRole::Input, l.float_byte_len(T::WIDTH), src_len)?;
    check_len(BufferRole::Output, l.sample_count(), dst_len)?;
    Ok(l.float_row_bytes(T::WIDTH))
}

/// Decode a Predictor-3 tile into band-planar `dst`, leaving `src` intact.
///
/// `src` must hold at least [`layout.float_byte_len(T::WIDTH)`](Layout::float_byte_len) bytes,
/// `dst` at least [`layout.sample_count()`](Layout::sample_count) elements and `scratch` at
/// least [`scratch_len`]`(layout, T::WIDTH)` bytes. See the [module docs](self) for the
/// band-planar layout.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `src`, `dst` or `scratch` is too
/// short; nothing is written in that case.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, FloatWidth, Layout};
///
/// // One row of [1.0, 2.0] as f64, Predictor-3 encoded.
/// let layout = Layout::planar(2, 1)?;
/// let tile = [0x3F, 0x01, 0xB0, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// let mut scratch = [0u8; 16];
/// assert_eq!(predictor3::scratch_len(layout, FloatWidth::F64), scratch.len());
/// let mut out = [0f64; 2];
/// predictor3::decode_to_planar(&tile, layout, &mut out, &mut scratch)?;
/// assert_eq!(out, [1.0, 2.0]);
/// # Ok::<(), deltiff::Error>(())
/// ```
pub fn decode_to_planar<T: FloatSample>(
    src: &[u8],
    layout: Layout,
    dst: &mut [T],
    scratch: &mut [u8],
) -> Result<()> {
    let row_bytes = check_decode::<T>(src.len(), layout, dst.len())?;
    let rows = Rows::copying(src, scratch, row_bytes)?;
    if layout.sample_count() > 0 {
        decode_rows(rows, layout, dst);
    }
    Ok(())
}

/// Like [`decode_to_planar`], but uses `buf` as the working space: its contents are destroyed
/// (bytes past the tile are left untouched). Needs no scratch.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` or `dst` is too short;
/// nothing is written in that case.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, Layout};
///
/// // binary16 [1.0, 2.0] = [0x3C00, 0x4000], Predictor-3 encoded.
/// let mut tile = [0x3C, 0x04, 0xC0, 0x00];
/// let mut out = [0u16; 2];
/// predictor3::decode_to_planar_in_place(&mut tile, Layout::planar(2, 1)?, &mut out)?;
/// assert_eq!(out, [0x3C00, 0x4000]);
/// # Ok::<(), deltiff::Error>(())
/// ```
pub fn decode_to_planar_in_place<T: FloatSample>(
    buf: &mut [u8],
    layout: Layout,
    dst: &mut [T],
) -> Result<()> {
    let row_bytes = check_decode::<T>(buf.len(), layout, dst.len())?;
    if layout.sample_count() > 0 {
        decode_rows(Rows::in_place(buf, row_bytes), layout, dst);
    }
    Ok(())
}

fn decode_chunky<const B: usize>(buf: &mut [u8], l: Layout, order: ByteOrder, scratch: &mut [u8]) {
    let simd = SimdToken::detect();
    let row_bytes = l.samples_per_row() * B;
    for row in buf[..row_bytes * l.height()].chunks_exact_mut(row_bytes) {
        decode_row_chunky::<B>(row, scratch, l.samples_per_pixel(), order, simd);
    }
}

/// Decode an immutable Predictor 3 tile into raw chunky samples in `order`.
///
/// Uses one scanline of [`scratch_len`] bytes to reconstruct the byte planes, then
/// interleaves them directly into `dst`. Both `src` and `dst` must hold at least
/// `layout.float_byte_len(width)` bytes. For streaming, use [`ChunkyRowCodec::decode_row_into`].
///
/// # Errors
/// Returns [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) before writing
/// anything if any buffer is too short, including scratch for a zero-height tile.
pub fn decode_chunky_into(
    src: &[u8],
    dst: &mut [u8],
    layout: Layout,
    width: FloatWidth,
    order: ByteOrder,
    scratch: &mut [u8],
) -> Result<()> {
    ChunkyRowCodec::new(layout, width, order).decode_rows_into(
        src,
        dst,
        scratch,
        layout.float_byte_len(width),
    )
}

/// Undo Predictor 3 in place on a tile, yielding raw **chunky** `width`-byte floating-point
/// samples in `order`; the inverse of [`encode_chunky_in_place`].
///
/// `buf` needs at least [`layout.float_byte_len(width)`](Layout::float_byte_len) bytes (trailing bytes are
/// left untouched) and `scratch` at least [`scratch_len`]`(layout, width)` bytes.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` or `scratch` is too short;
/// `buf` is left unmodified in that case.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, ByteOrder, FloatWidth, Layout};
///
/// let layout = Layout::planar(3, 1)?;
/// let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
/// let orig: Vec<u8> = [1.0f32, 2.0, 3.0].iter().flat_map(|v| v.to_be_bytes()).collect();
/// let mut tile = orig.clone();
/// predictor3::encode_chunky_in_place(
///     &mut tile,
///     layout,
///     FloatWidth::F32,
///     ByteOrder::Big,
///     &mut scratch,
/// )?;
/// predictor3::decode_chunky_in_place(
///     &mut tile,
///     layout,
///     FloatWidth::F32,
///     ByteOrder::Big,
///     &mut scratch,
/// )?;
/// assert_eq!(tile, orig);
/// # Ok::<(), deltiff::Error>(())
/// ```
pub fn decode_chunky_in_place(
    buf: &mut [u8],
    layout: Layout,
    width: FloatWidth,
    order: ByteOrder,
    scratch: &mut [u8],
) -> Result<()> {
    check_len(BufferRole::InPlace, layout.float_byte_len(width), buf.len())?;
    let scratch = take_row_scratch(scratch, layout.float_row_bytes(width))?;
    if layout.sample_count() == 0 {
        return Ok(());
    }
    match width {
        FloatWidth::F16 => decode_chunky::<2>(buf, layout, order, scratch),
        FloatWidth::F32 => decode_chunky::<4>(buf, layout, order, scratch),
        FloatWidth::F64 => decode_chunky::<8>(buf, layout, order, scratch),
        FloatWidth::CF64 => decode_chunky::<16>(buf, layout, order, scratch),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Whole-tile encode
// ---------------------------------------------------------------------------

fn encode_chunky<const B: usize>(buf: &mut [u8], l: Layout, order: ByteOrder, scratch: &mut [u8]) {
    let simd = SimdToken::detect();
    let row_bytes = l.samples_per_row() * B;
    for row in buf[..row_bytes * l.height()].chunks_exact_mut(row_bytes) {
        encode_row_chunky::<B>(row, scratch, l.samples_per_pixel(), order, simd);
    }
}

fn encode_planar<const B: usize, T: FloatSample>(
    src: &[T],
    l: Layout,
    dst: &mut [u8],
    scratch: &mut [u8],
) {
    let simd = SimdToken::detect();
    let (w, spp, pixels) = (l.width(), l.samples_per_pixel(), l.pixels());
    let row_bytes = l.samples_per_row() * B;
    for (y, row) in dst[..row_bytes * l.height()]
        .chunks_exact_mut(row_bytes)
        .enumerate()
    {
        encode_row_from_planar_strided::<B, T>(&src[y * w..], w, spp, pixels, row, scratch, simd);
    }
}

/// Encode a band-planar typed tile into Predictor-3 bytes; the inverse of
/// [`decode_to_planar`].
///
/// `src` needs at least [`layout.sample_count()`](Layout::sample_count) elements, `dst` at
/// least [`layout.float_byte_len(T::WIDTH)`](Layout::float_byte_len) bytes and `scratch` at least
/// [`scratch_len`]`(layout, T::WIDTH)` bytes.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `src`, `dst` or `scratch` is too
/// short; nothing is written in that case.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, Layout};
///
/// // 1.0 = 0x3F800000, 2.0 = 0x40000000: MSB-first planes [3F 40][80 00][00 00][00 00],
/// // differenced bytewise across the row.
/// let mut tile = [0u8; 8];
/// let mut scratch = [0u8; 8];
/// predictor3::encode_from_planar(&[1.0f32, 2.0], Layout::planar(2, 1)?, &mut tile, &mut scratch)?;
/// assert_eq!(tile, [0x3F, 0x01, 0x40, 0x80, 0, 0, 0, 0]);
/// # Ok::<(), deltiff::Error>(())
/// ```
pub fn encode_from_planar<T: FloatSample>(
    src: &[T],
    layout: Layout,
    dst: &mut [u8],
    scratch: &mut [u8],
) -> Result<()> {
    check_len(BufferRole::Input, layout.sample_count(), src.len())?;
    check_len(
        BufferRole::Output,
        layout.float_byte_len(T::WIDTH),
        dst.len(),
    )?;
    let scratch = take_row_scratch(scratch, layout.float_row_bytes(T::WIDTH))?;
    if layout.sample_count() == 0 {
        return Ok(());
    }
    match T::WIDTH {
        FloatWidth::F16 => encode_planar::<2, T>(src, layout, dst, scratch),
        FloatWidth::F32 => encode_planar::<4, T>(src, layout, dst, scratch),
        FloatWidth::F64 => encode_planar::<8, T>(src, layout, dst, scratch),
        FloatWidth::CF64 => encode_planar::<16, T>(src, layout, dst, scratch),
    }
    Ok(())
}

/// Apply Predictor 3 in place to a **chunky** tile of `width`-byte floating-point samples in
/// `order` (see the [module docs](self)); the inverse of [`decode_chunky_in_place`].
///
/// `buf` needs at least [`layout.float_byte_len(width)`](Layout::float_byte_len) bytes (trailing
/// bytes are left untouched) and `scratch` at least [`scratch_len`]`(layout, width)` bytes.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` or `scratch` is too short;
/// `buf` is left unmodified in that case.
///
/// # Examples
/// ```
/// use deltiff::{predictor3, ByteOrder, FloatWidth, Layout};
///
/// let layout = Layout::planar(3, 1)?;
/// let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
/// let mut tile: Vec<u8> = [1.0f32, 2.0, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect();
/// predictor3::encode_chunky_in_place(
///     &mut tile,
///     layout,
///     FloatWidth::F32,
///     ByteOrder::Little,
///     &mut scratch,
/// )?;
///
/// let mut out = [0f32; 3];
/// predictor3::decode_to_planar(&tile, layout, &mut out, &mut scratch)?;
/// assert_eq!(out, [1.0, 2.0, 3.0]);
/// # Ok::<(), deltiff::Error>(())
/// ```
pub fn encode_chunky_in_place(
    buf: &mut [u8],
    layout: Layout,
    width: FloatWidth,
    order: ByteOrder,
    scratch: &mut [u8],
) -> Result<()> {
    check_len(BufferRole::InPlace, layout.float_byte_len(width), buf.len())?;
    let scratch = take_row_scratch(scratch, layout.float_row_bytes(width))?;
    if layout.sample_count() == 0 {
        return Ok(());
    }
    match width {
        FloatWidth::F16 => encode_chunky::<2>(buf, layout, order, scratch),
        FloatWidth::F32 => encode_chunky::<4>(buf, layout, order, scratch),
        FloatWidth::F64 => encode_chunky::<8>(buf, layout, order, scratch),
        FloatWidth::CF64 => encode_chunky::<16>(buf, layout, order, scratch),
    }
    Ok(())
}

#[test]
fn codec_identity_ignores_backend() {
    let auto = RowCodec::new(Layout::new(4, 1, 3).unwrap());
    crate::tests::assert_same_codec(auto, RowCodec { simd: None, ..auto });
    assert_ne!(auto, RowCodec::new(Layout::new(3, 1, 4).unwrap()));
}
