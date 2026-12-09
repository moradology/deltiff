//! TIFF Predictor 3 (TIFF Technical Note 3): floating-point horizontal differencing.
//!
//! A Predictor-3 scanline is stored as `B` byte planes (most significant byte first), each
//! `width * samples_per_pixel` long, which are then horizontally differenced bytewise with a
//! stride of `samples_per_pixel`. Because the planes are always MSB-first, the encoded form is
//! independent of the file's byte order and decoding yields numeric values directly.
//!
//! # Buffer layout
//!
//! * **Encoded** tile bytes: the raw (decompressed) TIFF tile/strip.
//! * **Decoded** typed buffers are **band-planar**: with `pixels = width * height`, band `b`
//!   of pixel `(x, y)` lives at `dst[b * pixels + y * width + x]`. For single-band tiles this is
//!   ordinary row-major order. (Planar output is what the 3-band vector kernel produces
//!   natively.)
//! * **Encode** takes the same band-planar typed layout. The `*_in_place` byte variants instead
//!   use the raw TIFF **chunky** sample order, little-endian: sample `b` of pixel `(x, y)` is
//!   the `B`-byte value at `(y * width + x) * samples_per_pixel + b`.
//!
//! # Performance
//!
//! `f32` decoding vectorizes the prefix-sum (AVX2 / NEON / wasm128) and the plane transpose for
//! 1 and 3 bands (AVX2 / NEON; 1 band on wasm128). `f32` encoding vectorizes the plane shuffle
//! and the differencing (AVX2 / NEON). All other shapes and widths use scalar code.
//!
//! The `decode_*` functions take `&[u8]` and copy one scanline at a time into scratch space;
//! the `decode_*_in_place` variants consume (overwrite) the input buffer and avoid that copy.

use crate::rows::{
    diff_bytes_from, prefix_sum_scalar, prefix_sum_stride1, prefix_sum_stride3, shuffle4_msb_first,
    simd_available, unshuffle_row_f32_stride1, unshuffle_row_f32_stride3,
};
use crate::{Error, Result, TileLayout, f16_to_f32, f32_to_f16_bits, layout::Dims};

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

/// Source of mutable scanlines: either the caller's buffer, or per-row scratch copies.
enum Rows<'a> {
    InPlace(&'a mut [u8]),
    Copy { src: &'a [u8], scratch: Vec<u8> },
}

impl<'a> Rows<'a> {
    fn in_place(buf: &'a mut [u8]) -> Self {
        Rows::InPlace(buf)
    }

    fn copying(src: &'a [u8], row_bytes: usize) -> Self {
        Rows::Copy {
            src,
            scratch: vec![0u8; row_bytes],
        }
    }

    fn row(&mut self, y: usize, row_bytes: usize) -> &mut [u8] {
        match self {
            Rows::InPlace(buf) => &mut buf[y * row_bytes..(y + 1) * row_bytes],
            Rows::Copy { src, scratch } => {
                scratch.copy_from_slice(&src[y * row_bytes..(y + 1) * row_bytes]);
                scratch
            }
        }
    }
}

fn prefix_sum_bytes(row: &mut [u8], stride: usize, simd: bool) {
    match stride {
        1 => prefix_sum_stride1(row, simd),
        3 => prefix_sum_stride3(row, simd),
        s => prefix_sum_scalar(row, s),
    }
}

/// Scalar gather of one decoded scanline into the band-planar destination.
fn scatter_row<const B: usize, T: Copy>(
    row: &[u8],
    d: &Dims,
    y: usize,
    dst: &mut [T],
    conv: &impl Fn([u8; B]) -> T,
) {
    let spr = d.samples_per_row;
    for x in 0..d.width {
        for b in 0..d.spp {
            let idx = x * d.spp + b;
            let bytes: [u8; B] = std::array::from_fn(|k| row[(B - 1 - k) * spr + idx]);
            dst[b * d.pixels + y * d.width + x] = conv(bytes);
        }
    }
}

fn prepare_decode<const B: usize, T>(
    src_len: usize,
    layout: TileLayout,
    dst: &[T],
) -> Result<Option<Dims>> {
    let d = layout.dims(B)?;
    TileLayout::check_len(d.total_bytes, src_len)?;
    TileLayout::check_len(d.total_samples, dst.len())?;
    Ok((d.total_bytes > 0).then_some(d))
}

fn decode_generic<const B: usize, T: Copy>(
    mut rows: Rows<'_>,
    d: &Dims,
    dst: &mut [T],
    conv: impl Fn([u8; B]) -> T,
) {
    let simd = simd_available();
    for y in 0..d.height {
        let row = rows.row(y, d.row_bytes);
        prefix_sum_bytes(row, d.spp, simd);
        scatter_row::<B, T>(row, d, y, dst, &conv);
    }
}

fn decode_f32_core(mut rows: Rows<'_>, d: &Dims, dst: &mut [f32]) {
    let simd = simd_available();
    let (w, spr) = (d.width, d.samples_per_row);
    for y in 0..d.height {
        let row = rows.row(y, d.row_bytes);
        prefix_sum_bytes(row, d.spp, simd);
        let planes = [
            &row[..spr],
            &row[spr..2 * spr],
            &row[2 * spr..3 * spr],
            &row[3 * spr..4 * spr],
        ];
        match d.spp {
            1 => unshuffle_row_f32_stride1(planes, &mut dst[y * w..(y + 1) * w], simd),
            3 => {
                let (d0, rest) = dst.split_at_mut(d.pixels);
                let (d1, d2) = rest.split_at_mut(d.pixels);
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
            _ => scatter_row::<4, f32>(row, d, y, dst, &f32::from_le_bytes),
        }
    }
}

/// Decode a Predictor-3 `f32` tile into band-planar `dst` (see the [module docs](self)).
///
/// `src` must hold at least `width * height * samples_per_pixel * 4` bytes and `dst` at least
/// `width * height * samples_per_pixel` elements. NaN payloads and signed zeros are preserved
/// bit-exactly.
///
/// # Errors
/// [`Error::SizeMismatch`] if `src` or `dst` is too small (or the layout overflows);
/// [`Error::InvalidSamplesPerPixel`] if `samples_per_pixel == 0`.
pub fn decode_f32(src: &[u8], layout: TileLayout, dst: &mut [f32]) -> Result<()> {
    let Some(d) = prepare_decode::<4, f32>(src.len(), layout, dst)? else {
        return Ok(());
    };
    decode_f32_core(Rows::copying(src, d.row_bytes), &d, dst);
    Ok(())
}

/// Like [`decode_f32`], but decodes in place: the contents of `buf` are destroyed.
///
/// # Errors
/// Same as [`decode_f32`].
pub fn decode_f32_in_place(buf: &mut [u8], layout: TileLayout, dst: &mut [f32]) -> Result<()> {
    let Some(d) = prepare_decode::<4, f32>(buf.len(), layout, dst)? else {
        return Ok(());
    };
    decode_f32_core(Rows::in_place(buf), &d, dst);
    Ok(())
}

/// Decode a Predictor-3 `f64` tile into band-planar `dst`. See [`decode_f32`].
///
/// # Errors
/// Same as [`decode_f32`].
pub fn decode_f64(src: &[u8], layout: TileLayout, dst: &mut [f64]) -> Result<()> {
    let Some(d) = prepare_decode::<8, f64>(src.len(), layout, dst)? else {
        return Ok(());
    };
    decode_generic::<8, f64>(Rows::copying(src, d.row_bytes), &d, dst, f64::from_le_bytes);
    Ok(())
}

/// Like [`decode_f64`], but decodes in place: the contents of `buf` are destroyed.
///
/// # Errors
/// Same as [`decode_f32`].
pub fn decode_f64_in_place(buf: &mut [u8], layout: TileLayout, dst: &mut [f64]) -> Result<()> {
    let Some(d) = prepare_decode::<8, f64>(buf.len(), layout, dst)? else {
        return Ok(());
    };
    decode_generic::<8, f64>(Rows::in_place(buf), &d, dst, f64::from_le_bytes);
    Ok(())
}

/// Decode a Predictor-3 IEEE binary16 tile into raw `u16` bit patterns (band-planar).
/// Lossless: every bit, including NaN payloads, is preserved. See [`decode_f32`].
///
/// # Errors
/// Same as [`decode_f32`], with 2-byte samples.
pub fn decode_f16_bits(src: &[u8], layout: TileLayout, dst: &mut [u16]) -> Result<()> {
    let Some(d) = prepare_decode::<2, u16>(src.len(), layout, dst)? else {
        return Ok(());
    };
    decode_generic::<2, u16>(Rows::copying(src, d.row_bytes), &d, dst, u16::from_le_bytes);
    Ok(())
}

/// Like [`decode_f16_bits`], but decodes in place: the contents of `buf` are destroyed.
///
/// # Errors
/// Same as [`decode_f16_bits`].
pub fn decode_f16_bits_in_place(buf: &mut [u8], layout: TileLayout, dst: &mut [u16]) -> Result<()> {
    let Some(d) = prepare_decode::<2, u16>(buf.len(), layout, dst)? else {
        return Ok(());
    };
    decode_generic::<2, u16>(Rows::in_place(buf), &d, dst, u16::from_le_bytes);
    Ok(())
}

/// Decode a Predictor-3 IEEE binary16 tile, widening each sample to `f32` (band-planar).
///
/// # Errors
/// Same as [`decode_f16_bits`].
pub fn decode_f16(src: &[u8], layout: TileLayout, dst: &mut [f32]) -> Result<()> {
    let Some(d) = prepare_decode::<2, f32>(src.len(), layout, dst)? else {
        return Ok(());
    };
    let conv = |b: [u8; 2]| f16_to_f32(u16::from_le_bytes(b));
    decode_generic::<2, f32>(Rows::copying(src, d.row_bytes), &d, dst, conv);
    Ok(())
}

/// Like [`decode_f16`], but decodes in place: the contents of `buf` are destroyed.
///
/// # Errors
/// Same as [`decode_f16_bits`].
pub fn decode_f16_in_place(buf: &mut [u8], layout: TileLayout, dst: &mut [f32]) -> Result<()> {
    let Some(d) = prepare_decode::<2, f32>(buf.len(), layout, dst)? else {
        return Ok(());
    };
    let conv = |b: [u8; 2]| f16_to_f32(u16::from_le_bytes(b));
    decode_generic::<2, f32>(Rows::in_place(buf), &d, dst, conv);
    Ok(())
}

// ---------------------------------------------------------------------------
// Encode
// ---------------------------------------------------------------------------

/// Shuffle one little-endian chunky row into MSB-first planes in `scratch`, then difference the
/// planes back into `row`.
fn encode_row<const B: usize>(row: &mut [u8], scratch: &mut [u8], spp: usize, simd: bool) {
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
    diff_bytes_from(scratch, row, spp);
}

fn encode_in_place_impl<const B: usize>(buf: &mut [u8], layout: TileLayout) -> Result<()> {
    let d = layout.dims(B)?;
    TileLayout::check_len(d.total_bytes, buf.len())?;
    if d.total_bytes == 0 {
        return Ok(());
    }
    let simd = simd_available();
    let mut scratch = vec![0u8; d.row_bytes];
    for row in buf[..d.total_bytes].chunks_exact_mut(d.row_bytes) {
        encode_row::<B>(row, &mut scratch, d.spp, simd);
    }
    Ok(())
}

fn encode_typed<const B: usize, T: Copy>(
    src: &[T],
    layout: TileLayout,
    dst: &mut [u8],
    to_le: impl Fn(T) -> [u8; B],
) -> Result<()> {
    let d = layout.dims(B)?;
    TileLayout::check_len(d.total_samples, src.len())?;
    TileLayout::check_len(d.total_bytes, dst.len())?;
    if d.total_bytes == 0 {
        return Ok(());
    }
    let simd = simd_available();
    let mut scratch = vec![0u8; d.row_bytes];
    for (y, row) in dst[..d.total_bytes]
        .chunks_exact_mut(d.row_bytes)
        .enumerate()
    {
        for x in 0..d.width {
            for b in 0..d.spp {
                let off = (x * d.spp + b) * B;
                row[off..off + B].copy_from_slice(&to_le(src[b * d.pixels + y * d.width + x]));
            }
        }
        encode_row::<B>(row, &mut scratch, d.spp, simd);
    }
    Ok(())
}

/// Encode a band-planar `f32` tile into Predictor-3 bytes.
///
/// `src` needs at least `width * height * samples_per_pixel` elements; `dst` at least that many
/// times four bytes. The output is exactly what [`decode_f32`] consumes.
///
/// # Errors
/// [`Error::SizeMismatch`] / [`Error::InvalidSamplesPerPixel`], as for [`decode_f32`].
pub fn encode_f32(src: &[f32], layout: TileLayout, dst: &mut [u8]) -> Result<()> {
    encode_typed::<4, f32>(src, layout, dst, f32::to_le_bytes)
}

/// Encode a band-planar `f64` tile into Predictor-3 bytes. See [`encode_f32`].
///
/// # Errors
/// Same as [`encode_f32`].
pub fn encode_f64(src: &[f64], layout: TileLayout, dst: &mut [u8]) -> Result<()> {
    encode_typed::<8, f64>(src, layout, dst, f64::to_le_bytes)
}

/// Encode band-planar IEEE binary16 bit patterns into Predictor-3 bytes. See [`encode_f32`].
///
/// # Errors
/// Same as [`encode_f32`], with 2-byte samples.
pub fn encode_f16_bits(src: &[u16], layout: TileLayout, dst: &mut [u8]) -> Result<()> {
    encode_typed::<2, u16>(src, layout, dst, u16::to_le_bytes)
}

/// Encode a band-planar `f32` tile as binary16 (round-to-nearest-even via
/// [`f32_to_f16_bits`]) into Predictor-3 bytes.
///
/// # Errors
/// Same as [`encode_f16_bits`].
pub fn encode_f16(src: &[f32], layout: TileLayout, dst: &mut [u8]) -> Result<()> {
    encode_typed::<2, f32>(src, layout, dst, |v| f32_to_f16_bits(v).to_le_bytes())
}

/// Apply Predictor 3 in place to a little-endian, chunky tile of `bytes_per_sample`-wide
/// floating-point samples (2 = f16, 4 = f32, 8 = f64).
///
/// # Errors
/// [`Error::UnsupportedSampleWidth`] unless `bytes_per_sample` is 2, 4 or 8, plus the errors of
/// [`encode_f32`].
///
/// # Examples
/// ```
/// use tiff_predictor::{predictor3, TileLayout};
///
/// let layout = TileLayout::new(3, 1, 1);
/// let mut tile: Vec<u8> = [1.0f32, 2.0, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect();
/// predictor3::encode_in_place(&mut tile, layout, 4)?;
/// let mut out = [0f32; 3];
/// predictor3::decode_f32(&tile, layout, &mut out)?;
/// assert_eq!(out, [1.0, 2.0, 3.0]);
/// # Ok::<(), tiff_predictor::Error>(())
/// ```
pub fn encode_in_place(buf: &mut [u8], layout: TileLayout, bytes_per_sample: usize) -> Result<()> {
    match bytes_per_sample {
        2 => encode_in_place_impl::<2>(buf, layout),
        4 => encode_in_place_impl::<4>(buf, layout),
        8 => encode_in_place_impl::<8>(buf, layout),
        other => Err(Error::UnsupportedSampleWidth(other)),
    }
}
