use crate::{Error, Result};

/// Byte order of multi-byte samples in a raw tile/strip buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    /// Little-endian (`II` TIFF).
    Little,
    /// Big-endian (`MM` TIFF).
    Big,
}

/// Dimensions of a tile or strip: `width * height` pixels with `samples_per_pixel` interleaved
/// samples per pixel ("chunky" order). For planar TIFFs use `samples_per_pixel = 1`.
///
/// Predictors operate independently on each scanline of `width * samples_per_pixel` samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileLayout {
    /// Pixels per row.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// Interleaved samples per pixel (the Predictor 2/3 differencing stride). Must be `>= 1`.
    pub samples_per_pixel: usize,
}

/// Validated sizes derived from a [`TileLayout`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Dims {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) spp: usize,
    /// Pixels per band (`width * height`).
    pub(crate) pixels: usize,
    /// Samples per scanline (`width * spp`).
    pub(crate) samples_per_row: usize,
    /// Bytes per scanline.
    pub(crate) row_bytes: usize,
    /// Total samples (`pixels * spp`).
    pub(crate) total_samples: usize,
    /// Total bytes in the tile.
    pub(crate) total_bytes: usize,
}

impl TileLayout {
    /// Create a layout.
    #[must_use]
    pub const fn new(width: usize, height: usize, samples_per_pixel: usize) -> Self {
        Self {
            width,
            height,
            samples_per_pixel,
        }
    }

    /// Total number of samples (`width * height * samples_per_pixel`), or `None` on overflow
    /// or if `samples_per_pixel == 0` (an invalid layout, rejected by every codec entry point).
    #[must_use]
    pub fn sample_count(&self) -> Option<usize> {
        if self.samples_per_pixel == 0 {
            return None;
        }
        self.width
            .checked_mul(self.height)?
            .checked_mul(self.samples_per_pixel)
    }

    /// Total byte size for `bytes_per_sample`-wide samples, or `None` on overflow or if
    /// `samples_per_pixel == 0`.
    #[must_use]
    pub fn byte_len(&self, bytes_per_sample: usize) -> Option<usize> {
        self.sample_count()?.checked_mul(bytes_per_sample)
    }

    pub(crate) fn dims(&self, bytes_per_sample: usize) -> Result<Dims> {
        if self.samples_per_pixel == 0 {
            return Err(Error::InvalidSamplesPerPixel);
        }
        let overflow = Error::SizeMismatch {
            expected: usize::MAX,
            got: 0,
        };
        let pixels = self.width.checked_mul(self.height).ok_or(overflow)?;
        let samples_per_row = self
            .width
            .checked_mul(self.samples_per_pixel)
            .ok_or(overflow)?;
        let row_bytes = samples_per_row
            .checked_mul(bytes_per_sample)
            .ok_or(overflow)?;
        let total_samples = pixels.checked_mul(self.samples_per_pixel).ok_or(overflow)?;
        let total_bytes = row_bytes.checked_mul(self.height).ok_or(overflow)?;
        Ok(Dims {
            width: self.width,
            height: self.height,
            spp: self.samples_per_pixel,
            pixels,
            samples_per_row,
            row_bytes,
            total_samples,
            total_bytes,
        })
    }

    /// Validate `dims` plus a buffer holding `len` units of `needed` (bytes or samples).
    pub(crate) fn check_len(needed: usize, got: usize) -> Result<()> {
        if got < needed {
            Err(Error::SizeMismatch {
                expected: needed,
                got,
            })
        } else {
            Ok(())
        }
    }
}
