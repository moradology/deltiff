//! TIFF Predictor 2: horizontal differencing.
//!
//! Each scanline is differenced per sample channel with sample-width wrapping arithmetic:
//! `out[x] = in[x] - in[x - samples_per_pixel]`. Both directions operate **in place** on raw
//! tile/strip bytes in the given [`ByteOrder`], so they work for every integer width (and for
//! float data stored with Predictor 2, which differences the raw bit patterns).
//!
//! SIMD paths (AVX2 / NEON / wasm128, selected at runtime or compile time) cover:
//!
//! | operation | SIMD coverage |
//! |-----------|---------------|
//! | decode    | `u8` with 1 or 3 samples/pixel; little-endian `u16`/`u32` with 1 sample/pixel |
//! | encode    | little-endian 1/2/4/8-byte with 1 sample/pixel; `u8` with 3 samples/pixel (AVX2, NEON) |
//!
//! Everything else uses a scalar path with identical results.

use crate::rows::{SimdToken, decode_row_p2, encode_row_p2};
use crate::{ByteOrder, Error, Result, TileLayout};

fn prepare(buf_len: usize, layout: TileLayout, bytes_per_sample: usize) -> Result<Option<usize>> {
    if !matches!(bytes_per_sample, 1 | 2 | 4 | 8) {
        return Err(Error::UnsupportedSampleWidth(bytes_per_sample));
    }
    let d = layout.dims(bytes_per_sample)?;
    TileLayout::check_len(d.total_bytes, buf_len)?;
    Ok((d.total_bytes > 0).then_some(d.row_bytes))
}

/// Undo horizontal differencing (Predictor 2) in place.
///
/// `buf` holds at least `width * height * samples_per_pixel * bytes_per_sample` bytes in the
/// given byte order; trailing bytes are left untouched. `bytes_per_sample` must be 1, 2, 4 or 8.
///
/// # Errors
/// [`Error::UnsupportedSampleWidth`], [`Error::InvalidSamplesPerPixel`], or
/// [`Error::SizeMismatch`] if `buf` is too short (or the layout size overflows).
///
/// # Examples
/// ```
/// use tiff_predictor::{predictor2, ByteOrder, TileLayout};
///
/// // One row of four little-endian u16 samples, differenced: 10, +5, +5, -3.
/// let mut buf: Vec<u8> = [10u16, 5, 5, 3u16.wrapping_neg()]
///     .iter()
///     .flat_map(|v| v.to_le_bytes())
///     .collect();
/// predictor2::decode_in_place(&mut buf, TileLayout::new(4, 1, 1), 2, ByteOrder::Little)?;
/// let out: Vec<u16> = buf.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
/// assert_eq!(out, [10, 15, 20, 17]);
/// # Ok::<(), tiff_predictor::Error>(())
/// ```
pub fn decode_in_place(
    buf: &mut [u8],
    layout: TileLayout,
    bytes_per_sample: usize,
    byte_order: ByteOrder,
) -> Result<()> {
    let Some(row_bytes) = prepare(buf.len(), layout, bytes_per_sample)? else {
        return Ok(());
    };
    let total = row_bytes * layout.height;
    let simd = SimdToken::detect();
    for row in buf[..total].chunks_exact_mut(row_bytes) {
        decode_row_p2(
            row,
            layout.samples_per_pixel,
            bytes_per_sample,
            byte_order,
            simd,
        );
    }
    Ok(())
}

/// Apply horizontal differencing (Predictor 2) in place; the inverse of [`decode_in_place`].
///
/// # Errors
/// Same as [`decode_in_place`].
///
/// # Examples
/// ```
/// use tiff_predictor::{predictor2, ByteOrder, TileLayout};
///
/// let layout = TileLayout::new(5, 2, 3); // 5x2 RGB, u8
/// let original: Vec<u8> = (0..30u8).map(|i| i.wrapping_mul(37)).collect();
/// let mut buf = original.clone();
/// predictor2::encode_in_place(&mut buf, layout, 1, ByteOrder::Little)?;
/// assert_ne!(buf, original);
/// predictor2::decode_in_place(&mut buf, layout, 1, ByteOrder::Little)?;
/// assert_eq!(buf, original);
/// # Ok::<(), tiff_predictor::Error>(())
/// ```
pub fn encode_in_place(
    buf: &mut [u8],
    layout: TileLayout,
    bytes_per_sample: usize,
    byte_order: ByteOrder,
) -> Result<()> {
    let Some(row_bytes) = prepare(buf.len(), layout, bytes_per_sample)? else {
        return Ok(());
    };
    let total = row_bytes * layout.height;
    let simd = SimdToken::detect();
    for row in buf[..total].chunks_exact_mut(row_bytes) {
        encode_row_p2(
            row,
            layout.samples_per_pixel,
            bytes_per_sample,
            byte_order,
            simd,
        );
    }
    Ok(())
}
