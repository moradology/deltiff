use crate::{Error, Result};

/// Byte order of multi-byte samples in a raw tile/strip buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    /// Little-endian (`II` TIFF).
    Little,
    /// Big-endian (`MM` TIFF).
    Big,
}

/// Width of one sample in bytes, for [`predictor2`](crate::predictor2).
///
/// Predictor 2 differences raw bit patterns, so the same width covers unsigned, signed and
/// floating-point samples.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleWidth {
    /// 1-byte samples (`u8`, `i8`).
    One = 1,
    /// 2-byte samples (`u16`, `i16`, binary16).
    Two = 2,
    /// 4-byte samples (`u32`, `i32`, `f32`).
    Four = 4,
    /// 8-byte samples (`u64`, `i64`, `f64`).
    Eight = 8,
}

impl SampleWidth {
    /// The width for `n`-byte samples, or `None` unless `n` is 1, 2, 4 or 8.
    ///
    /// ```
    /// use tiff_predictor::SampleWidth;
    ///
    /// assert_eq!(SampleWidth::from_bytes(2), Some(SampleWidth::Two));
    /// assert_eq!(SampleWidth::from_bytes(3), None);
    /// ```
    #[must_use]
    pub const fn from_bytes(n: usize) -> Option<Self> {
        match n {
            1 => Some(Self::One),
            2 => Some(Self::Two),
            4 => Some(Self::Four),
            8 => Some(Self::Eight),
            _ => None,
        }
    }

    /// Bytes per sample.
    #[must_use]
    pub const fn bytes(self) -> usize {
        self as usize
    }
}

/// Width of one IEEE 754 floating-point sample, for [`predictor3`](crate::predictor3).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatWidth {
    /// binary16 (half precision).
    F16 = 2,
    /// binary32 (`f32`).
    F32 = 4,
    /// binary64 (`f64`).
    F64 = 8,
}

impl FloatWidth {
    /// The width for `n`-byte floats, or `None` unless `n` is 2, 4 or 8.
    ///
    /// ```
    /// use tiff_predictor::FloatWidth;
    ///
    /// assert_eq!(FloatWidth::from_bytes(4), Some(FloatWidth::F32));
    /// assert_eq!(FloatWidth::from_bytes(1), None);
    /// ```
    #[must_use]
    pub const fn from_bytes(n: usize) -> Option<Self> {
        match n {
            2 => Some(Self::F16),
            4 => Some(Self::F32),
            8 => Some(Self::F64),
            _ => None,
        }
    }

    /// Bytes per sample.
    #[must_use]
    pub const fn bytes(self) -> usize {
        self as usize
    }

    pub(crate) const fn sample_width(self) -> SampleWidth {
        match self {
            Self::F16 => SampleWidth::Two,
            Self::F32 => SampleWidth::Four,
            Self::F64 => SampleWidth::Eight,
        }
    }
}

impl From<FloatWidth> for SampleWidth {
    fn from(w: FloatWidth) -> Self {
        w.sample_width()
    }
}

/// Validated dimensions of a tile or strip: `width * height` pixels with `samples_per_pixel`
/// interleaved samples per pixel ("chunky" order). For planar TIFFs use
/// `samples_per_pixel = 1`.
///
/// Predictors operate independently on each scanline of `width * samples_per_pixel` samples.
///
/// [`Layout::new`] guarantees `samples_per_pixel >= 1` and that the byte size of the layout
/// (and of one scanline) fits in `usize` for every sample width, so the size accessors are
/// infallible. Zero width or height is allowed and describes an empty tile.
///
/// # Examples
/// ```
/// use tiff_predictor::{Error, Layout, SampleWidth};
///
/// let l = Layout::new(256, 256, 3)?;
/// assert_eq!(l.sample_count(), 256 * 256 * 3);
/// assert_eq!(l.row_bytes(SampleWidth::Two), 256 * 3 * 2);
/// assert_eq!(l.byte_len(SampleWidth::Four), 256 * 256 * 3 * 4);
///
/// assert_eq!(Layout::new(8, 8, 0), Err(Error::ZeroSamplesPerPixel));
/// assert_eq!(Layout::new(usize::MAX, 2, 1), Err(Error::LayoutOverflow));
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Layout {
    width: usize,
    height: usize,
    samples_per_pixel: usize,
}

/// Bytes in the widest supported sample; [`Layout::new`] proves sizes for this width.
const MAX_SAMPLE_BYTES: usize = 8;

impl Layout {
    /// Validate and create a layout.
    ///
    /// # Errors
    /// [`Error::ZeroSamplesPerPixel`] if `samples_per_pixel == 0`; [`Error::LayoutOverflow`]
    /// if `width * samples_per_pixel * 8` or `width * height * samples_per_pixel * 8`
    /// overflows `usize`.
    pub const fn new(width: usize, height: usize, samples_per_pixel: usize) -> Result<Self> {
        if samples_per_pixel == 0 {
            return Err(Error::ZeroSamplesPerPixel);
        }
        let Some(samples_per_row) = width.checked_mul(samples_per_pixel) else {
            return Err(Error::LayoutOverflow);
        };
        let Some(max_row_bytes) = samples_per_row.checked_mul(MAX_SAMPLE_BYTES) else {
            return Err(Error::LayoutOverflow);
        };
        if max_row_bytes.checked_mul(height).is_none() {
            return Err(Error::LayoutOverflow);
        }
        Ok(Self {
            width,
            height,
            samples_per_pixel,
        })
    }

    /// Validate and create a layout for a single scanline (`height == 1`).
    ///
    /// Useful with the row-wise streaming entry points in [`predictor2`](crate::predictor2)
    /// and [`predictor3`](crate::predictor3) when only the scanline width and band count are
    /// known.
    ///
    /// # Errors
    /// [`Error::ZeroSamplesPerPixel`] if `samples_per_pixel == 0`; [`Error::LayoutOverflow`]
    /// if `width * samples_per_pixel * 8` overflows `usize`.
    ///
    /// # Examples
    /// ```
    /// use tiff_predictor::{Layout, SampleWidth};
    ///
    /// let row = Layout::row(256, 3)?;
    /// assert_eq!(row.width(), 256);
    /// assert_eq!(row.height(), 1);
    /// assert_eq!(row.samples_per_row(), 256 * 3);
    /// assert_eq!(row.row_bytes(SampleWidth::Two), 256 * 3 * 2);
    /// # Ok::<(), tiff_predictor::Error>(())
    /// ```
    pub const fn row(width: usize, samples_per_pixel: usize) -> Result<Self> {
        Self::new(width, 1, samples_per_pixel)
    }

    /// Pixels per row.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Rows.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Interleaved samples per pixel (the Predictor 2/3 differencing stride); always `>= 1`.
    #[must_use]
    pub const fn samples_per_pixel(&self) -> usize {
        self.samples_per_pixel
    }

    /// Total number of samples: `width * height * samples_per_pixel`.
    #[must_use]
    pub const fn sample_count(&self) -> usize {
        self.pixels() * self.samples_per_pixel
    }

    /// Bytes in one scanline of `width`-byte samples: `width * samples_per_pixel * width.bytes()`.
    #[must_use]
    pub const fn row_bytes(&self, width: SampleWidth) -> usize {
        self.samples_per_row() * width.bytes()
    }

    /// Bytes in the whole tile: `width * height * samples_per_pixel * width.bytes()`.
    #[must_use]
    pub const fn byte_len(&self, width: SampleWidth) -> usize {
        self.row_bytes(width) * self.height
    }

    /// Pixels per band: `width * height`.
    pub(crate) const fn pixels(&self) -> usize {
        self.width * self.height
    }

    /// Samples per scanline: `width * samples_per_pixel`.
    #[must_use]
    pub const fn samples_per_row(&self) -> usize {
        self.width * self.samples_per_pixel
    }
}
