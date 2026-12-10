use core::fmt;

/// Errors returned by [`Layout::new`](crate::Layout::new) and the predictor and shuffle entry
/// points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// [`Layout::new`](crate::Layout::new) was given `samples_per_pixel == 0`.
    ZeroSamplesPerPixel,
    /// [`Layout::new`](crate::Layout::new) was given dimensions whose size in bytes
    /// (`width * height * samples_per_pixel * 8`, or one scanline of it) overflows `usize`.
    LayoutOverflow,
    /// A predictor buffer (input, output or scratch) is shorter than the layout requires.
    ///
    /// Predictor buffers only need to be *at least* this long: bytes or elements past the
    /// required prefix are left untouched.
    BufferTooSmall {
        /// Number of elements required: bytes for `&[u8]` buffers, samples for typed buffers.
        needed: usize,
        /// Number of elements actually provided.
        got: usize,
    },
    /// A [`shuffle`](crate::shuffle) buffer does not have exactly the length the other
    /// buffers imply.
    LengthMismatch {
        /// Required length in bytes.
        expected: usize,
        /// Actual length in bytes.
        got: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ZeroSamplesPerPixel => f.write_str("samples_per_pixel must be at least 1"),
            Error::LayoutOverflow => f.write_str("layout size overflows usize"),
            Error::BufferTooSmall { needed, got } => {
                write!(f, "buffer too small: needed {needed}, got {got}")
            }
            Error::LengthMismatch { expected, got } => {
                write!(f, "buffer length mismatch: expected {expected}, got {got}")
            }
        }
    }
}

impl core::error::Error for Error {}

/// Convenience alias for `Result<T, tiff_predictor::Error>`.
pub type Result<T> = core::result::Result<T, Error>;

/// Fail with [`Error::BufferTooSmall`] unless `got >= needed`.
pub(crate) const fn check_len(needed: usize, got: usize) -> Result<()> {
    if got < needed {
        Err(Error::BufferTooSmall { needed, got })
    } else {
        Ok(())
    }
}
