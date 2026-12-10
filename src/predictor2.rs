//! TIFF Predictor 2: horizontal differencing.
//!
//! Each scanline is differenced per sample channel with sample-width wrapping arithmetic:
//! `out[x] = in[x] - in[x - samples_per_pixel]`. Both directions operate **in place** on raw
//! chunky tile/strip bytes in the given [`ByteOrder`], so they work for every integer width
//! (and for float data stored with Predictor 2, which differences the raw bit patterns).
//!
//! SIMD paths (AVX2 / NEON / wasm128, selected at runtime or compile time) cover:
//!
//! | operation | SIMD coverage |
//! |-----------|---------------|
//! | decode    | `u8` with 1 or 3 samples/pixel; little-endian `u16`/`u32` with 1 sample/pixel |
//! | encode    | little-endian 1/2/4/8-byte with 1 sample/pixel; `u8` with 3 samples/pixel (AVX2, NEON) |
//!
//! Everything else uses a scalar path with identical results.

use crate::error::check_len;
use crate::rows::{SimdToken, decode_row_p2, encode_row_p2};
use crate::{ByteOrder, Layout, Result, SampleWidth};

/// Shared driver: validate `buf`, then run `row_fn` over every scanline.
fn for_each_row(
    buf: &mut [u8],
    layout: Layout,
    width: SampleWidth,
    order: ByteOrder,
    row_fn: impl Fn(&mut [u8], usize, SampleWidth, ByteOrder, Option<SimdToken>),
) -> Result<()> {
    let total = layout.byte_len(width);
    check_len(total, buf.len())?;
    if total == 0 {
        return Ok(());
    }
    let simd = SimdToken::detect();
    let spp = layout.samples_per_pixel();
    for row in buf[..total].chunks_exact_mut(layout.row_bytes(width)) {
        row_fn(row, spp, width, order, simd);
    }
    Ok(())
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
/// use tiff_predictor::{predictor2, ByteOrder, Layout, SampleWidth};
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
/// # Ok::<(), tiff_predictor::Error>(())
/// ```
pub fn decode_in_place(
    buf: &mut [u8],
    layout: Layout,
    width: SampleWidth,
    order: ByteOrder,
) -> Result<()> {
    for_each_row(buf, layout, width, order, decode_row_p2)
}

/// Apply horizontal differencing (Predictor 2) in place; the inverse of [`decode_in_place`].
///
/// # Errors
/// Same as [`decode_in_place`].
///
/// # Examples
/// ```
/// use tiff_predictor::{predictor2, ByteOrder, Layout, SampleWidth};
///
/// let layout = Layout::new(5, 2, 3)?; // 5x2 RGB, u8
/// let original: Vec<u8> = (0..30u8).map(|i| i.wrapping_mul(37)).collect();
/// let mut buf = original.clone();
/// predictor2::encode_in_place(&mut buf, layout, SampleWidth::One, ByteOrder::Little)?;
/// assert_ne!(buf, original);
/// predictor2::decode_in_place(&mut buf, layout, SampleWidth::One, ByteOrder::Little)?;
/// assert_eq!(buf, original);
/// # Ok::<(), tiff_predictor::Error>(())
/// ```
pub fn encode_in_place(
    buf: &mut [u8],
    layout: Layout,
    width: SampleWidth,
    order: ByteOrder,
) -> Result<()> {
    for_each_row(buf, layout, width, order, encode_row_p2)
}
