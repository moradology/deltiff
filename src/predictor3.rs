//! TIFF Predictor 3 (TIFF Technical Note 3): floating-point horizontal differencing.
//!
//! A Predictor-3 scanline is stored as `B` byte planes (most significant byte first), each
//! `width * samples_per_pixel` long, which are then horizontally differenced bytewise with a
//! stride of `samples_per_pixel`. Because the planes are always MSB-first, the encoded form is
//! independent of the file's byte order and decoding yields numeric values directly.
//!
//! # Sample types
//!
//! The typed entry points are generic over [`FloatSample`], which is implemented for `f32`,
//! `f64` and `u16` (IEEE binary16 bit patterns; use [`f16_to_f32`](crate::f16_to_f32) and
//! [`f32_to_f16_bits`](crate::f32_to_f16_bits) to convert). Every bit, including NaN payloads,
//! signed zeros and subnormals, round-trips exactly.
//!
//! # Buffer layout
//!
//! * **Encoded** bytes: the raw (decompressed) TIFF tile/strip.
//! * **Typed** buffers are **band-planar**, as the function names say: with
//!   `pixels = width * height`, band `b` of pixel `(x, y)` lives at
//!   `dst[b * pixels + y * width + x]`. For single-band tiles this is ordinary row-major order.
//!   (Planar output is what the 3-band vector kernel produces natively.)
//! * [`encode_chunky_in_place`] instead takes raw TIFF **chunky** little-endian bytes: sample
//!   `b` of pixel `(x, y)` is the `B`-byte value at `(y * width + x) * samples_per_pixel + b`.
//!
//! Every buffer only needs to be *at least* as long as the layout requires; elements past that
//! prefix are left untouched.
//!
//! # Scratch memory
//!
//! [`decode_to_planar`] (which leaves its input intact), [`encode_from_planar`] and
//! [`encode_chunky_in_place`] need one scanline of caller-supplied scratch,
//! [`scratch_len`] bytes; [`decode_to_planar_in_place`] consumes its input instead. The crate
//! never allocates: reuse one scratch buffer across tiles. Bytes of `scratch` past the first
//! scanline are left untouched. Every buffer, scratch included, is validated before any work is
//! done (even for zero-area layouts), so an error leaves all outputs unmodified.
//!
//! # Performance
//!
//! `f32` decoding vectorizes the prefix-sum (AVX2 / NEON / wasm128) and the plane transpose for
//! 1 and 3 bands (AVX2 / NEON; 1 band on wasm128). `f32` encoding vectorizes the plane shuffle
//! and the differencing (AVX2 / NEON). All other shapes and widths use scalar code.
//!
//! # Examples
//! ```
//! use tiff_predictor::{predictor3, FloatWidth, Layout};
//!
//! let layout = Layout::new(4, 2, 1)?;
//! let pixels = [1.5f32, -2.0, 0.0, 8.25, 3.0, 3.0, -0.0, 1e-3];
//! let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
//!
//! let mut tile = [0u8; 32];
//! predictor3::encode_from_planar(&pixels, layout, &mut tile, &mut scratch)?;
//! let mut out = [0f32; 8];
//! predictor3::decode_to_planar(&tile, layout, &mut out, &mut scratch)?;
//! assert_eq!(out, pixels);
//! # Ok::<(), tiff_predictor::Error>(())
//! ```

use crate::error::check_len;
use crate::rows::{
    SimdToken, diff_bytes_from, prefix_sum_scalar, prefix_sum_stride1, prefix_sum_stride3,
    shuffle4_msb_first, unshuffle_row_f32_stride1, unshuffle_row_f32_stride3,
};
use crate::{FloatWidth, Layout, Result};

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
/// use tiff_predictor::{predictor3::FloatSample, FloatWidth};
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
}

impl FloatSample for u16 {
    const WIDTH: FloatWidth = FloatWidth::F16;
}

/// Number of scratch bytes [`decode_to_planar`], [`encode_from_planar`] and
/// [`encode_chunky_in_place`] need: one scanline, `width * samples_per_pixel * width.bytes()`.
///
/// This is required even when `height == 0`, so a buffer sized by `scratch_len` is valid for
/// every layout of the same width and band count.
///
/// # Examples
/// ```
/// use tiff_predictor::{predictor3, FloatWidth, Layout};
///
/// let layout = Layout::new(256, 256, 3)?;
/// assert_eq!(predictor3::scratch_len(layout, FloatWidth::F32), 256 * 3 * 4);
/// # Ok::<(), tiff_predictor::Error>(())
/// ```
#[must_use]
pub const fn scratch_len(layout: Layout, width: FloatWidth) -> usize {
    layout.row_bytes(width.sample_width())
}

/// Validate a caller-supplied scratch buffer and narrow it to exactly one scanline.
fn take_row_scratch(scratch: &mut [u8], row_bytes: usize) -> Result<&mut [u8]> {
    check_len(row_bytes, scratch.len())?;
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
// Decode
// ---------------------------------------------------------------------------

fn prefix_sum_bytes(row: &mut [u8], stride: usize, simd: Option<SimdToken>) {
    match stride {
        1 => prefix_sum_stride1(row, simd),
        3 => prefix_sum_stride3(row, simd),
        s => prefix_sum_scalar(row, s),
    }
}

/// Scalar gather of one decoded scanline into the band-planar destination.
fn scatter_row<const B: usize, T: FloatSample>(row: &[u8], l: Layout, y: usize, dst: &mut [T]) {
    let (w, spp, spr, pixels) = (
        l.width(),
        l.samples_per_pixel(),
        l.samples_per_row(),
        l.pixels(),
    );
    for x in 0..w {
        for b in 0..spp {
            let idx = x * spp + b;
            let bytes: [u8; B] = core::array::from_fn(|k| row[(B - 1 - k) * spr + idx]);
            dst[b * pixels + y * w + x] = T::read_le_sample(&bytes, TOKEN);
        }
    }
}

fn decode_generic<const B: usize, T: FloatSample>(mut rows: Rows<'_>, l: Layout, dst: &mut [T]) {
    let simd = SimdToken::detect();
    for y in 0..l.height() {
        let row = rows.row(y);
        prefix_sum_bytes(row, l.samples_per_pixel(), simd);
        scatter_row::<B, T>(row, l, y, dst);
    }
}

fn decode_rows_f32(mut rows: Rows<'_>, l: Layout, dst: &mut [f32]) {
    let simd = SimdToken::detect();
    let (w, spr, pixels) = (l.width(), l.samples_per_row(), l.pixels());
    for y in 0..l.height() {
        let row = rows.row(y);
        prefix_sum_bytes(row, l.samples_per_pixel(), simd);
        let planes = [
            &row[..spr],
            &row[spr..2 * spr],
            &row[2 * spr..3 * spr],
            &row[3 * spr..4 * spr],
        ];
        match l.samples_per_pixel() {
            1 => unshuffle_row_f32_stride1(planes, &mut dst[y * w..(y + 1) * w], simd),
            3 => {
                let (d0, rest) = dst.split_at_mut(pixels);
                let (d1, d2) = rest.split_at_mut(pixels);
                unshuffle_row_f32_stride3(
                    planes,
                    [
                        &mut d0[y * w..(y + 1) * w],
                        &mut d1[y * w..(y + 1) * w],
                        &mut d2[y * w..(y + 1) * w],
                    ],
                    simd,
                );
            }
            _ => scatter_row::<4, f32>(row, l, y, dst),
        }
    }
}

/// Decode every row of a validated, non-empty layout.
fn decode_rows<T: FloatSample>(rows: Rows<'_>, l: Layout, dst: &mut [T]) {
    if let Some(dst) = T::as_f32_samples(dst, TOKEN) {
        return decode_rows_f32(rows, l, dst);
    }
    match T::WIDTH {
        FloatWidth::F16 => decode_generic::<2, T>(rows, l, dst),
        FloatWidth::F32 => decode_generic::<4, T>(rows, l, dst),
        FloatWidth::F64 => decode_generic::<8, T>(rows, l, dst),
    }
}

/// Validate the encoded and typed buffer lengths; returns the scanline length in bytes.
fn check_decode<T: FloatSample>(src_len: usize, l: Layout, dst_len: usize) -> Result<usize> {
    let width = T::WIDTH.sample_width();
    check_len(l.byte_len(width), src_len)?;
    check_len(l.sample_count(), dst_len)?;
    Ok(l.row_bytes(width))
}

/// Decode a Predictor-3 tile into band-planar `dst`, leaving `src` intact.
///
/// `src` must hold at least [`layout.byte_len(T::WIDTH.into())`](Layout::byte_len) bytes,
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
/// use tiff_predictor::{predictor3, FloatWidth, Layout};
///
/// // One row of [1.0, 2.0] as f64, Predictor-3 encoded.
/// let layout = Layout::new(2, 1, 1)?;
/// let tile = [0x3F, 0x01, 0xB0, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// let mut scratch = [0u8; 16];
/// assert_eq!(predictor3::scratch_len(layout, FloatWidth::F64), scratch.len());
/// let mut out = [0f64; 2];
/// predictor3::decode_to_planar(&tile, layout, &mut out, &mut scratch)?;
/// assert_eq!(out, [1.0, 2.0]);
/// # Ok::<(), tiff_predictor::Error>(())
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
/// use tiff_predictor::{predictor3, Layout};
///
/// // binary16 [1.0, 2.0] = [0x3C00, 0x4000], Predictor-3 encoded.
/// let mut tile = [0x3C, 0x04, 0xC0, 0x00];
/// let mut out = [0u16; 2];
/// predictor3::decode_to_planar_in_place(&mut tile, Layout::new(2, 1, 1)?, &mut out)?;
/// assert_eq!(out, [0x3C00, 0x4000]);
/// # Ok::<(), tiff_predictor::Error>(())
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

// ---------------------------------------------------------------------------
// Encode
// ---------------------------------------------------------------------------

/// Shuffle one little-endian chunky row into MSB-first planes in `scratch`, then difference the
/// planes back into `row`.
fn encode_row<const B: usize>(
    row: &mut [u8],
    scratch: &mut [u8],
    spp: usize,
    simd: Option<SimdToken>,
) {
    let spr = row.len() / B;
    if B == 4 {
        let (a, rest) = scratch.split_at_mut(spr);
        let (b, rest) = rest.split_at_mut(spr);
        let (c, d) = rest.split_at_mut(spr);
        shuffle4_msb_first(row, [a, b, c, d], simd);
    } else {
        for i in 0..spr {
            for k in 0..B {
                scratch[k * spr + i] = row[i * B + (B - 1 - k)];
            }
        }
    }
    diff_bytes_from(scratch, row, spp, simd);
}

fn encode_chunky<const B: usize>(buf: &mut [u8], l: Layout, scratch: &mut [u8]) {
    let simd = SimdToken::detect();
    let row_bytes = l.samples_per_row() * B;
    for row in buf[..row_bytes * l.height()].chunks_exact_mut(row_bytes) {
        encode_row::<B>(row, scratch, l.samples_per_pixel(), simd);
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
        for x in 0..w {
            for b in 0..spp {
                let off = (x * spp + b) * B;
                src[b * pixels + y * w + x].write_le_sample(&mut row[off..off + B], TOKEN);
            }
        }
        encode_row::<B>(row, scratch, spp, simd);
    }
}

/// Encode a band-planar typed tile into Predictor-3 bytes; the inverse of
/// [`decode_to_planar`].
///
/// `src` needs at least [`layout.sample_count()`](Layout::sample_count) elements, `dst` at
/// least [`layout.byte_len(T::WIDTH.into())`](Layout::byte_len) bytes and `scratch` at least
/// [`scratch_len`]`(layout, T::WIDTH)` bytes.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `src`, `dst` or `scratch` is too
/// short; nothing is written in that case.
///
/// # Examples
/// ```
/// use tiff_predictor::{predictor3, Layout};
///
/// // 1.0 = 0x3F800000, 2.0 = 0x40000000: MSB-first planes [3F 40][80 00][00 00][00 00],
/// // differenced bytewise across the row.
/// let mut tile = [0u8; 8];
/// let mut scratch = [0u8; 8];
/// predictor3::encode_from_planar(&[1.0f32, 2.0], Layout::new(2, 1, 1)?, &mut tile, &mut scratch)?;
/// assert_eq!(tile, [0x3F, 0x01, 0x40, 0x80, 0, 0, 0, 0]);
/// # Ok::<(), tiff_predictor::Error>(())
/// ```
pub fn encode_from_planar<T: FloatSample>(
    src: &[T],
    layout: Layout,
    dst: &mut [u8],
    scratch: &mut [u8],
) -> Result<()> {
    let width = T::WIDTH.sample_width();
    check_len(layout.sample_count(), src.len())?;
    check_len(layout.byte_len(width), dst.len())?;
    let scratch = take_row_scratch(scratch, layout.row_bytes(width))?;
    if layout.sample_count() == 0 {
        return Ok(());
    }
    match T::WIDTH {
        FloatWidth::F16 => encode_planar::<2, T>(src, layout, dst, scratch),
        FloatWidth::F32 => encode_planar::<4, T>(src, layout, dst, scratch),
        FloatWidth::F64 => encode_planar::<8, T>(src, layout, dst, scratch),
    }
    Ok(())
}

/// Apply Predictor 3 in place to a little-endian, **chunky** tile of `width`-byte
/// floating-point samples (see the [module docs](self)).
///
/// `buf` needs at least [`layout.byte_len(width.into())`](Layout::byte_len) bytes (trailing
/// bytes are left untouched) and `scratch` at least [`scratch_len`]`(layout, width)` bytes.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` or `scratch` is too short;
/// `buf` is left unmodified in that case.
///
/// # Examples
/// ```
/// use tiff_predictor::{predictor3, FloatWidth, Layout};
///
/// let layout = Layout::new(3, 1, 1)?;
/// let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
/// let mut tile: Vec<u8> = [1.0f32, 2.0, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect();
/// predictor3::encode_chunky_in_place(&mut tile, layout, FloatWidth::F32, &mut scratch)?;
///
/// let mut out = [0f32; 3];
/// predictor3::decode_to_planar(&tile, layout, &mut out, &mut scratch)?;
/// assert_eq!(out, [1.0, 2.0, 3.0]);
/// # Ok::<(), tiff_predictor::Error>(())
/// ```
pub fn encode_chunky_in_place(
    buf: &mut [u8],
    layout: Layout,
    width: FloatWidth,
    scratch: &mut [u8],
) -> Result<()> {
    let sample_width = width.sample_width();
    check_len(layout.byte_len(sample_width), buf.len())?;
    let scratch = take_row_scratch(scratch, layout.row_bytes(sample_width))?;
    if layout.sample_count() == 0 {
        return Ok(());
    }
    match width {
        FloatWidth::F16 => encode_chunky::<2>(buf, layout, scratch),
        FloatWidth::F32 => encode_chunky::<4>(buf, layout, scratch),
        FloatWidth::F64 => encode_chunky::<8>(buf, layout, scratch),
    }
    Ok(())
}
