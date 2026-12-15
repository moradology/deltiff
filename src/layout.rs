use core::fmt;

use crate::{Error, Result};

/// Byte order of multi-byte samples in a raw tile/strip buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    /// Little-endian (`II` TIFF).
    Little,
    /// Big-endian (`MM` TIFF).
    Big,
}

impl ByteOrder {
    /// Native byte order of the target architecture.
    ///
    /// ```
    /// use deltiff::ByteOrder;
    ///
    /// #[cfg(target_endian = "little")]
    /// assert_eq!(ByteOrder::NATIVE, ByteOrder::Little);
    /// #[cfg(target_endian = "big")]
    /// assert_eq!(ByteOrder::NATIVE, ByteOrder::Big);
    /// ```
    #[cfg(target_endian = "little")]
    pub const NATIVE: Self = Self::Little;

    /// Native byte order of the target architecture.
    #[cfg(target_endian = "big")]
    pub const NATIVE: Self = Self::Big;
}

impl fmt::Display for ByteOrder {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Little => "little-endian",
            Self::Big => "big-endian",
        })
    }
}

/// Width of one sample in bytes, for [`predictor2`](crate::predictor2).
///
/// Predictor 2 differences raw bit patterns, so the same width covers unsigned, signed and
/// floating-point samples.
#[repr(u8)]
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SampleWidth {
    /// 1-byte samples (`u8`, `i8`).
    One = 1,
    /// 2-byte samples (`u16`, `i16`, binary16).
    Two = 2,
    /// 4-byte samples (`u32`, `i32`, `f32`).
    Four = 4,
    /// 8-byte samples (`u64`, `i64`, `f64`).
    Eight = 8,
    /// 16-byte samples (e.g. complex binary64 / `CFloat64`).
    Sixteen = 16,
}

impl SampleWidth {
    /// The width for `n`-byte samples, or `None` unless `n` is 1, 2, 4, 8 or 16.
    ///
    /// ```
    /// use deltiff::SampleWidth;
    ///
    /// assert_eq!(SampleWidth::from_bytes(2), Some(SampleWidth::Two));
    /// assert_eq!(SampleWidth::from_bytes(16), Some(SampleWidth::Sixteen));
    /// assert_eq!(SampleWidth::from_bytes(3), None);
    /// ```
    #[inline]
    #[must_use]
    pub const fn from_bytes(n: usize) -> Option<Self> {
        match n {
            1 => Some(Self::One),
            2 => Some(Self::Two),
            4 => Some(Self::Four),
            8 => Some(Self::Eight),
            16 => Some(Self::Sixteen),
            _ => None,
        }
    }

    /// Bytes per sample.
    #[inline]
    #[must_use]
    pub const fn bytes(self) -> usize {
        self as usize
    }
}

impl TryFrom<usize> for SampleWidth {
    type Error = Error;

    #[inline]
    fn try_from(n: usize) -> Result<Self> {
        Self::from_bytes(n).ok_or(Error::InvalidSampleWidth { got: n })
    }
}

impl fmt::Display for SampleWidth {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::One => "1-byte",
            Self::Two => "2-byte",
            Self::Four => "4-byte",
            Self::Eight => "8-byte",
            Self::Sixteen => "16-byte",
        })
    }
}

/// Width of one IEEE 754 floating-point sample, for [`predictor3`](crate::predictor3).
#[repr(u8)]
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FloatWidth {
    /// binary16 (half precision).
    F16 = 2,
    /// binary32 (`f32`).
    F32 = 4,
    /// binary64 (`f64`).
    F64 = 8,
    /// 16-byte complex binary64 (`CFloat64`, `SampleFormat = 6`, `BitsPerSample = 128`).
    CF64 = 16,
}

impl FloatWidth {
    /// The width for `n`-byte floats, or `None` unless `n` is 2, 4, 8 or 16.
    ///
    /// ```
    /// use deltiff::FloatWidth;
    ///
    /// assert_eq!(FloatWidth::from_bytes(4), Some(FloatWidth::F32));
    /// assert_eq!(FloatWidth::from_bytes(16), Some(FloatWidth::CF64));
    /// assert_eq!(FloatWidth::from_bytes(1), None);
    /// ```
    #[inline]
    #[must_use]
    pub const fn from_bytes(n: usize) -> Option<Self> {
        match n {
            2 => Some(Self::F16),
            4 => Some(Self::F32),
            8 => Some(Self::F64),
            16 => Some(Self::CF64),
            _ => None,
        }
    }

    /// Bytes per sample.
    #[inline]
    #[must_use]
    pub const fn bytes(self) -> usize {
        self as usize
    }

    #[inline]
    pub(crate) const fn sample_width(self) -> SampleWidth {
        match self {
            Self::F16 => SampleWidth::Two,
            Self::F32 => SampleWidth::Four,
            Self::F64 => SampleWidth::Eight,
            Self::CF64 => SampleWidth::Sixteen,
        }
    }
}

impl From<FloatWidth> for SampleWidth {
    #[inline]
    fn from(w: FloatWidth) -> Self {
        w.sample_width()
    }
}

impl TryFrom<usize> for FloatWidth {
    type Error = Error;

    #[inline]
    fn try_from(n: usize) -> Result<Self> {
        Self::from_bytes(n).ok_or(Error::InvalidFloatWidth { got: n })
    }
}

impl TryFrom<SampleWidth> for FloatWidth {
    type Error = Error;

    #[inline]
    fn try_from(w: SampleWidth) -> Result<Self> {
        match w {
            SampleWidth::One => Err(Error::InvalidFloatWidth { got: 1 }),
            SampleWidth::Two => Ok(Self::F16),
            SampleWidth::Four => Ok(Self::F32),
            SampleWidth::Eight => Ok(Self::F64),
            SampleWidth::Sixteen => Ok(Self::CF64),
        }
    }
}

impl fmt::Display for FloatWidth {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::CF64 => "cf64",
        })
    }
}

/// Named-field tile or strip dimensions for [`Layout::from_dims`] and [`Layout::try_from`].
///
/// Using `TileDims` makes `width`, `height`, and `samples_per_pixel` self-documenting at the call
/// site so they cannot be accidentally transposed with `(height, width, channels)` conventions.
///
/// # Examples
/// ```
/// use deltiff::{Layout, TileDims};
///
/// let layout = Layout::from_dims(TileDims {
///     width: 256,
///     height: 128,
///     samples_per_pixel: 3,
/// })?;
/// assert_eq!(layout, Layout::new(256, 128, 3)?);
/// assert_eq!(TileDims::from(layout).width, 256);
/// # Ok::<(), deltiff::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileDims {
    /// Pixels per scanline (the horizontal differencing axis).
    pub width: usize,
    /// Number of scanlines.
    pub height: usize,
    /// Interleaved samples per pixel (differencing stride); must be `>= 1`.
    pub samples_per_pixel: usize,
}

impl Default for TileDims {
    /// An empty, single-band tile.
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            samples_per_pixel: 1,
        }
    }
}

impl TileDims {
    /// Validate these dimensions into a [`Layout`].
    ///
    /// # Errors
    /// Same as [`Layout::new`].
    #[inline]
    pub const fn into_layout(self) -> Result<Layout> {
        Layout::new(self.width, self.height, self.samples_per_pixel)
    }
}

impl TryFrom<TileDims> for Layout {
    type Error = Error;

    #[inline]
    fn try_from(dims: TileDims) -> Result<Self> {
        dims.into_layout()
    }
}

impl From<Layout> for TileDims {
    #[inline]
    fn from(layout: Layout) -> Self {
        Self {
            width: layout.width,
            height: layout.height,
            samples_per_pixel: layout.samples_per_pixel,
        }
    }
}

/// Validated dimensions of a tile or strip: `width * height` pixels with `samples_per_pixel`
/// interleaved samples per pixel ("chunky" order). For single-band or planar TIFFs use
/// [`Layout::planar`] (`samples_per_pixel = 1`).
///
/// Predictors operate independently on each scanline of `width * samples_per_pixel` samples.
///
/// [`Layout::new`] guarantees `samples_per_pixel >= 1` and that the byte size of the layout
/// (and of one scanline) fits in `usize` for every sample width, so the size accessors are
/// infallible. Zero width or height is allowed and describes an empty tile.
///
/// # Examples
/// ```
/// use deltiff::{Error, FloatWidth, Layout, SampleWidth};
///
/// let l = Layout::new(256, 256, 3)?;
/// assert_eq!(l.sample_count(), 256 * 256 * 3);
/// assert_eq!(l.row_bytes(SampleWidth::Two), 256 * 3 * 2);
/// assert_eq!(l.float_byte_len(FloatWidth::F32), 256 * 256 * 3 * 4);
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
const MAX_SAMPLE_BYTES: usize = 16;

impl Layout {
    /// Validate and create a layout.
    ///
    /// For single-band / planar tiles prefer [`Layout::planar`]; for multi-band tiles where
    /// positional `(width, height, samples_per_pixel)` arguments could be confused with
    /// `(height, width, channels)`, prefer [`Layout::from_dims`].
    ///
    /// # Errors
    /// [`Error::ZeroSamplesPerPixel`] if `samples_per_pixel == 0`; [`Error::LayoutOverflow`]
    /// if `width * samples_per_pixel * 16` or `width * height * samples_per_pixel * 16`
    /// overflows `usize`.
    #[inline]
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

    /// Validate and create a layout from named [`TileDims`].
    ///
    /// # Errors
    /// Same as [`Layout::new`].
    #[inline]
    pub const fn from_dims(dims: TileDims) -> Result<Self> {
        Self::new(dims.width, dims.height, dims.samples_per_pixel)
    }

    /// Validate and create a single-band / planar layout (`samples_per_pixel == 1`).
    ///
    /// Covers single-band scientific rasters and separate-plane (`PlanarConfiguration = 2`)
    /// TIFF tiles without passing a trailing `1`.
    ///
    /// # Errors
    /// [`Error::LayoutOverflow`] if `width * 16` or `width * height * 16` overflows `usize`.
    ///
    /// # Examples
    /// ```
    /// use deltiff::{FloatWidth, Layout};
    ///
    /// let tile = Layout::planar(256, 256)?;
    /// assert_eq!(tile.samples_per_pixel(), 1);
    /// assert_eq!(tile.float_byte_len(FloatWidth::F32), 256 * 256 * 4);
    /// # Ok::<(), deltiff::Error>(())
    /// ```
    #[inline]
    pub const fn planar(width: usize, height: usize) -> Result<Self> {
        Self::new(width, height, 1)
    }

    /// Validate and create a layout for a single scanline (`height == 1`).
    ///
    /// Useful with the row-wise streaming entry points in [`predictor2`](crate::predictor2)
    /// and [`predictor3`](crate::predictor3) when only the scanline width and band count are
    /// known.
    ///
    /// # Errors
    /// [`Error::ZeroSamplesPerPixel`] if `samples_per_pixel == 0`; [`Error::LayoutOverflow`]
    /// if `width * samples_per_pixel * 16` overflows `usize`.
    ///
    /// # Examples
    /// ```
    /// use deltiff::{Layout, SampleWidth};
    ///
    /// let row = Layout::row(256, 3)?;
    /// assert_eq!(row.width(), 256);
    /// assert_eq!(row.height(), 1);
    /// assert_eq!(row.samples_per_row(), 256 * 3);
    /// assert_eq!(row.row_bytes(SampleWidth::Two), 256 * 3 * 2);
    /// # Ok::<(), deltiff::Error>(())
    /// ```
    #[inline]
    pub const fn row(width: usize, samples_per_pixel: usize) -> Result<Self> {
        Self::new(width, 1, samples_per_pixel)
    }

    /// Pixels per row.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Rows.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Interleaved samples per pixel (the Predictor 2/3 differencing stride); always `>= 1`.
    #[inline]
    #[must_use]
    pub const fn samples_per_pixel(&self) -> usize {
        self.samples_per_pixel
    }

    /// Total number of samples: `width * height * samples_per_pixel`.
    #[inline]
    #[must_use]
    pub const fn sample_count(&self) -> usize {
        self.pixels() * self.samples_per_pixel
    }

    /// Bytes in one scanline of `width`-byte samples: `width * samples_per_pixel * width.bytes()`.
    #[inline]
    #[must_use]
    pub const fn row_bytes(&self, width: SampleWidth) -> usize {
        self.samples_per_row() * width.bytes()
    }

    /// Bytes in the whole tile: `width * height * samples_per_pixel * width.bytes()`.
    #[inline]
    #[must_use]
    pub const fn byte_len(&self, width: SampleWidth) -> usize {
        self.row_bytes(width) * self.height
    }

    /// Bytes in one scanline of `width`-byte floating-point samples:
    /// `width * samples_per_pixel * width.bytes()`.
    #[inline]
    #[must_use]
    pub const fn float_row_bytes(&self, width: FloatWidth) -> usize {
        self.row_bytes(width.sample_width())
    }

    /// Bytes in the whole tile of `width`-byte floating-point samples:
    /// `width * height * samples_per_pixel * width.bytes()`.
    #[inline]
    #[must_use]
    pub const fn float_byte_len(&self, width: FloatWidth) -> usize {
        self.byte_len(width.sample_width())
    }

    /// Pixels per band: `width * height`.
    #[inline]
    pub(crate) const fn pixels(&self) -> usize {
        self.width * self.height
    }

    /// Samples per scanline: `width * samples_per_pixel`.
    #[inline]
    #[must_use]
    pub const fn samples_per_row(&self) -> usize {
        self.width * self.samples_per_pixel
    }
}

impl fmt::Display for Layout {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}x{}x{}",
            self.width, self.height, self.samples_per_pixel
        )
    }
}
