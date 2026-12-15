//! TIFF Predictor 2: horizontal differencing.
//!
//! Each scanline is differenced per sample channel with sample-width wrapping arithmetic:
//! `out[x] = in[x] - in[x - samples_per_pixel]`. Both directions operate **in place** on raw
//! chunky tile/strip bytes in the given [`ByteOrder`], so they work for every integer width
//! (and for float data stored with Predictor 2, which differences the raw bit patterns).
//!
//! # Whole-tile vs. row-wise streaming
//!
//! * [`decode_in_place`] and [`encode_in_place`] process every scanline of a tile or strip.
//! * [`decode_row_in_place`] and [`encode_row_in_place`] process a single scanline, allowing
//!   streaming decoders to unfilter one row in L1 cache and immediately consume it (e.g. for
//!   nodata checks, statistics, or slab scatter) without a second pass over the tile.
//! * [`RowCodec`] hoists scanline geometry and SIMD feature detection once before a row loop.
//!
//! SIMD paths (AVX2 / NEON / wasm128, selected at runtime or compile time) cover:
//!
//! | operation | SIMD coverage |
//! |-----------|---------------|
//! | decode    | `u8` with 1, 3 or 4 samples/pixel; little-endian `u16`/`u32` with 1 sample/pixel |
//! | encode    | little-endian 1/2/4/8-byte with 1 sample/pixel; `u8` with 3 or 4 samples/pixel (AVX2, NEON) |
//!
//! Everything else uses a scalar path with identical results.

use crate::error::check_len;
use crate::rows::{SimdToken, decode_row_p2, encode_row_p2};
use crate::{BufferRole, ByteOrder, Layout, Result, SampleWidth};

/// Pre-validated, SIMD-dispatched Predictor 2 scanline codec.
///
/// Constructing a `RowCodec` resolves SIMD feature detection and computes the scanline byte
/// length once, so per-row calls in a streaming loop pay only a single length check before
/// entering the kernel. `RowCodec` is a lightweight `Copy` value with no heap allocations.
///
/// # Examples
/// ```
/// use deltiff::{predictor2, ByteOrder, Layout, SampleWidth};
///
/// let layout = Layout::new(4, 2, 1)?;
/// let codec = predictor2::RowCodec::new(layout, SampleWidth::One, ByteOrder::Little);
/// assert_eq!(codec.row_bytes(), 4);
///
/// let mut tile = [10u8, 1, 1, 1, 20, 2, 2, 2];
/// for row in tile.chunks_exact_mut(codec.row_bytes()) {
///     codec.decode_row_in_place(row)?;
/// }
/// assert_eq!(tile, [10, 11, 12, 13, 20, 22, 24, 26]);
/// # Ok::<(), deltiff::Error>(())
/// ```
///
/// Equality and hashing ignore the detected SIMD backend.
#[derive(Debug, Clone, Copy)]
pub struct RowCodec {
    row_bytes: usize,
    spp: usize,
    width: SampleWidth,
    order: ByteOrder,
    simd: Option<SimdToken>,
}

impl RowCodec {
    fn config(&self) -> (usize, usize, SampleWidth, ByteOrder) {
        (self.row_bytes, self.spp, self.width, self.order)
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
    /// Create a Predictor 2 scanline codec for `layout`, `width` and `order`.
    ///
    /// Only `layout.width()` and `layout.samples_per_pixel()` are used; `layout.height()` is
    /// ignored.
    #[inline]
    #[must_use]
    pub fn new(layout: Layout, width: SampleWidth, order: ByteOrder) -> Self {
        Self {
            row_bytes: layout.row_bytes(width),
            spp: layout.samples_per_pixel(),
            width,
            order,
            simd: SimdToken::detect(),
        }
    }

    /// Bytes in one scanline: `width * samples_per_pixel * sample_width.bytes()`.
    #[inline]
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Interleaved samples per pixel (differencing stride).
    #[inline]
    #[must_use]
    pub const fn samples_per_pixel(&self) -> usize {
        self.spp
    }

    /// Width of one sample in bytes.
    #[inline]
    #[must_use]
    pub const fn sample_width(&self) -> SampleWidth {
        self.width
    }

    /// Byte order of multi-byte samples.
    #[inline]
    #[must_use]
    pub const fn byte_order(&self) -> ByteOrder {
        self.order
    }

    #[inline(always)]
    fn decode_row_exact(&self, row: &mut [u8]) {
        decode_row_p2(row, self.spp, self.width, self.order, self.simd);
    }

    #[inline(always)]
    fn encode_row_exact(&self, row: &mut [u8]) {
        encode_row_p2(row, self.spp, self.width, self.order, self.simd);
    }

    /// Undo horizontal differencing (Predictor 2) in place on a single scanline.
    ///
    /// `row` must hold at least [`Self::row_bytes`] bytes; trailing bytes are left untouched.
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `row` is shorter than
    /// [`Self::row_bytes`]; `row` is then left unmodified.
    #[inline]
    pub fn decode_row_in_place(&self, row: &mut [u8]) -> Result<()> {
        check_len(BufferRole::InPlace, self.row_bytes, row.len())?;
        if self.row_bytes > 0 {
            self.decode_row_exact(&mut row[..self.row_bytes]);
        }
        Ok(())
    }

    /// Apply horizontal differencing (Predictor 2) in place on a single scanline; the inverse
    /// of [`Self::decode_row_in_place`].
    ///
    /// `row` must hold at least [`Self::row_bytes`] bytes; trailing bytes are left untouched.
    ///
    /// # Errors
    /// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `row` is shorter than
    /// [`Self::row_bytes`]; `row` is then left unmodified.
    #[inline]
    pub fn encode_row_in_place(&self, row: &mut [u8]) -> Result<()> {
        check_len(BufferRole::InPlace, self.row_bytes, row.len())?;
        if self.row_bytes > 0 {
            self.encode_row_exact(&mut row[..self.row_bytes]);
        }
        Ok(())
    }
}

/// Shared whole-tile driver: validate `buf`, construct a [`RowCodec`] once, then run `row_fn`
/// over every scanline.
fn for_each_row(
    buf: &mut [u8],
    layout: Layout,
    width: SampleWidth,
    order: ByteOrder,
    row_fn: impl Fn(&RowCodec, &mut [u8]),
) -> Result<()> {
    let total = layout.byte_len(width);
    check_len(BufferRole::InPlace, total, buf.len())?;
    if total == 0 {
        return Ok(());
    }
    let codec = RowCodec::new(layout, width, order);
    for row in buf[..total].chunks_exact_mut(codec.row_bytes()) {
        row_fn(&codec, row);
    }
    Ok(())
}

/// Undo horizontal differencing (Predictor 2) in place on a single scanline.
///
/// `row` must hold at least [`layout.row_bytes(width)`](Layout::row_bytes) bytes of chunky
/// samples in the given byte order; trailing bytes are left untouched. Only `layout.width()`
/// and `layout.samples_per_pixel()` are used (`layout.height()` is ignored).
///
/// For decoding many rows in a loop, prefer [`RowCodec`] to hoist SIMD feature detection.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `row` is too short; `row` is
/// then left unmodified.
///
/// # Examples
/// ```
/// use deltiff::{predictor2, ByteOrder, Layout, SampleWidth};
///
/// let layout = Layout::row(4, 1)?;
/// let mut row = [10u8, 5, 2, 1];
/// predictor2::decode_row_in_place(&mut row, layout, SampleWidth::One, ByteOrder::Little)?;
/// assert_eq!(row, [10, 15, 17, 18]);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
pub fn decode_row_in_place(
    row: &mut [u8],
    layout: Layout,
    width: SampleWidth,
    order: ByteOrder,
) -> Result<()> {
    RowCodec::new(layout, width, order).decode_row_in_place(row)
}

/// Apply horizontal differencing (Predictor 2) in place on a single scanline; the inverse of
/// [`decode_row_in_place`].
///
/// `row` must hold at least [`layout.row_bytes(width)`](Layout::row_bytes) bytes; trailing
/// bytes are left untouched. Only `layout.width()` and `layout.samples_per_pixel()` are used
/// (`layout.height()` is ignored).
///
/// For encoding many rows in a loop, prefer [`RowCodec`] to hoist SIMD feature detection.
///
/// # Errors
/// Same as [`decode_row_in_place`].
///
/// # Examples
/// ```
/// use deltiff::{predictor2, ByteOrder, Layout, SampleWidth};
///
/// let layout = Layout::row(4, 1)?;
/// let mut row = [10u8, 15, 17, 18];
/// predictor2::encode_row_in_place(&mut row, layout, SampleWidth::One, ByteOrder::Little)?;
/// assert_eq!(row, [10, 5, 2, 1]);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[inline]
pub fn encode_row_in_place(
    row: &mut [u8],
    layout: Layout,
    width: SampleWidth,
    order: ByteOrder,
) -> Result<()> {
    RowCodec::new(layout, width, order).encode_row_in_place(row)
}

/// Undo horizontal differencing (Predictor 2) in place.
///
/// `buf` holds at least [`layout.byte_len(width)`](Layout::byte_len) bytes of chunky samples
/// in the given byte order; trailing bytes are left untouched.
///
/// # Errors
/// [`Error::BufferTooSmall`](crate::Error::BufferTooSmall) if `buf` is too short; `buf` is then
/// left unmodified.
///
/// # Examples
/// ```
/// use deltiff::{predictor2, ByteOrder, Layout, SampleWidth};
///
/// // One row of four little-endian u16 samples, differenced: 10, +5, +5, -3.
/// let mut buf: Vec<u8> = [10u16, 5, 5, 3u16.wrapping_neg()]
///     .iter()
///     .flat_map(|v| v.to_le_bytes())
///     .collect();
/// let layout = Layout::new(4, 1, 1)?;
/// predictor2::decode_in_place(&mut buf, layout, SampleWidth::Two, ByteOrder::Little)?;
/// let out: Vec<u16> = buf.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
/// assert_eq!(out, [10, 15, 20, 17]);
/// # Ok::<(), deltiff::Error>(())
/// ```
pub fn decode_in_place(
    buf: &mut [u8],
    layout: Layout,
    width: SampleWidth,
    order: ByteOrder,
) -> Result<()> {
    for_each_row(buf, layout, width, order, RowCodec::decode_row_exact)
}

/// Apply horizontal differencing (Predictor 2) in place; the inverse of [`decode_in_place`].
///
/// # Errors
/// Same as [`decode_in_place`].
///
/// # Examples
/// ```
/// use deltiff::{predictor2, ByteOrder, Layout, SampleWidth};
///
/// let layout = Layout::new(5, 2, 3)?; // 5x2 RGB, u8
/// let original: Vec<u8> = (0..30u8).map(|i| i.wrapping_mul(37)).collect();
/// let mut buf = original.clone();
/// predictor2::encode_in_place(&mut buf, layout, SampleWidth::One, ByteOrder::Little)?;
/// assert_ne!(buf, original);
/// predictor2::decode_in_place(&mut buf, layout, SampleWidth::One, ByteOrder::Little)?;
/// assert_eq!(buf, original);
/// # Ok::<(), deltiff::Error>(())
/// ```
pub fn encode_in_place(
    buf: &mut [u8],
    layout: Layout,
    width: SampleWidth,
    order: ByteOrder,
) -> Result<()> {
    for_each_row(buf, layout, width, order, RowCodec::encode_row_exact)
}

#[test]
fn codec_identity_ignores_backend() {
    let auto = RowCodec::new(
        Layout::new(4, 1, 3).unwrap(),
        SampleWidth::Two,
        ByteOrder::Little,
    );
    crate::tests::assert_same_codec(auto, RowCodec { simd: None, ..auto });
    assert_ne!(
        auto,
        RowCodec {
            order: ByteOrder::Big,
            ..auto
        }
    );
}
