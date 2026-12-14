use core::fmt;

/// Which buffer parameter failed a length check in [`Error::BufferTooSmall`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BufferRole {
    /// Source / input buffer (`src`, or `buf` in `decode_to_planar_in_place`).
    Input,
    /// Destination / output buffer (`dst`).
    Output,
    /// In-place data buffer (`buf` or `row`).
    InPlace,
    /// Caller-supplied scratch buffer (`scratch`).
    Scratch,
}

impl fmt::Display for BufferRole {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Input => "input",
            Self::Output => "output",
            Self::InPlace => "in-place",
            Self::Scratch => "scratch",
        })
    }
}

/// Errors returned by [`Layout::new`](crate::Layout::new), width conversions, and the predictor
/// and shuffle entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// [`Layout::new`](crate::Layout::new) was given `samples_per_pixel == 0`.
    ZeroSamplesPerPixel,
    /// [`Layout::new`](crate::Layout::new) was given dimensions whose size in bytes
    /// (`width * height * samples_per_pixel * 16`, or one scanline of it) overflows `usize`.
    LayoutOverflow,
    /// A predictor buffer (input, output, in-place, or scratch) is shorter than the layout
    /// requires.
    ///
    /// Predictor buffers only need to be *at least* this long: bytes or elements past the
    /// required prefix are left untouched.
    BufferTooSmall {
        /// Which buffer parameter was too short.
        buffer: BufferRole,
        /// Number of elements required: bytes for `&[u8]` buffers, samples for typed buffers.
        needed: usize,
        /// Number of elements actually provided.
        got: usize,
    },
    /// A [`shuffle`](crate::shuffle) buffer does not have the exact length implied by the other
    /// buffers or element size.
    LengthMismatch {
        /// Required length in bytes.
        expected: usize,
        /// Actual length in bytes.
        got: usize,
    },
    /// [`shuffle::shuffle_bytes`](crate::shuffle::shuffle_bytes) or
    /// [`shuffle::unshuffle_bytes`](crate::shuffle::unshuffle_bytes) was given `elem_size == 0`.
    ZeroElementSize,
    /// [`SampleWidth::try_from`](crate::SampleWidth) was given a byte width other than 1, 2, 4,
    /// 8, or 16.
    InvalidSampleWidth {
        /// The unsupported byte width.
        got: usize,
    },
    /// [`FloatWidth::try_from`](crate::FloatWidth) was given a byte width other than 2, 4, 8,
    /// or 16.
    InvalidFloatWidth {
        /// The unsupported byte width.
        got: usize,
    },
    /// An entry point that supports only a fixed set of `samples_per_pixel` values (for
    /// example the single-band
    /// [`stats::decode_f32_predictor2_with_stats`](crate::stats::decode_f32_predictor2_with_stats))
    /// was given a layout with an unsupported count.
    UnsupportedSamplesPerPixel {
        /// The unsupported `samples_per_pixel`.
        got: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ZeroSamplesPerPixel => f.write_str("samples_per_pixel must be at least 1"),
            Error::LayoutOverflow => f.write_str("layout size overflows usize"),
            Error::BufferTooSmall {
                buffer,
                needed,
                got,
            } => {
                write!(f, "{buffer} buffer too small: needed {needed}, got {got}")
            }
            Error::LengthMismatch { expected, got } => {
                write!(f, "buffer length mismatch: expected {expected}, got {got}")
            }
            Error::UnsupportedSamplesPerPixel { got } => {
                write!(f, "unsupported samples_per_pixel: {got}")
            }
            Error::ZeroElementSize => f.write_str("element size must be at least 1"),
            Error::InvalidSampleWidth { got } => {
                write!(
                    f,
                    "invalid sample width: {got} bytes (expected 1, 2, 4, 8, or 16)"
                )
            }
            Error::InvalidFloatWidth { got } => {
                write!(
                    f,
                    "invalid float width: {got} bytes (expected 2, 4, 8, or 16)"
                )
            }
        }
    }
}

impl core::error::Error for Error {}

/// Convenience alias for `Result<T, deltiff::Error>`.
pub type Result<T> = core::result::Result<T, Error>;

/// Fail with [`Error::BufferTooSmall`] unless `got >= needed`.
#[inline]
pub(crate) const fn check_len(buffer: BufferRole, needed: usize, got: usize) -> Result<()> {
    if got < needed {
        Err(Error::BufferTooSmall {
            buffer,
            needed,
            got,
        })
    } else {
        Ok(())
    }
}
