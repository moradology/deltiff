use core::fmt;

/// Errors returned by the predictor and shuffle entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A buffer is shorter than the layout requires (or the layout size overflows `usize`,
    /// in which case `expected` is `usize::MAX`).
    SizeMismatch {
        /// Number of elements (bytes, or samples for typed buffers) required.
        expected: usize,
        /// Number of elements actually provided.
        got: usize,
    },
    /// `samples_per_pixel` was zero.
    InvalidSamplesPerPixel,
    /// The sample width is not supported by the requested operation.
    UnsupportedSampleWidth(usize),
    /// Scratch space could not be allocated. Only the allocating Predictor 3 entry points
    /// return this; the `*_with_scratch` and `*_in_place` decode variants never allocate.
    AllocationFailed {
        /// Number of bytes requested.
        bytes: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::SizeMismatch { expected, got } => {
                write!(f, "buffer size mismatch: expected {expected}, got {got}")
            }
            Error::InvalidSamplesPerPixel => f.write_str("samples_per_pixel must be >= 1"),
            Error::UnsupportedSampleWidth(b) => {
                write!(f, "unsupported sample width: {b} bytes")
            }
            Error::AllocationFailed { bytes } => {
                write!(f, "failed to allocate {bytes} bytes of scratch space")
            }
        }
    }
}

impl core::error::Error for Error {}

/// Convenience alias for `Result<T, tiff_predictor::Error>`.
pub type Result<T> = core::result::Result<T, Error>;
