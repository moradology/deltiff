//! SIMD-accelerated TIFF **Predictor 2** (horizontal differencing) and **Predictor 3**
//! (floating-point byte-plane differencing), plus byte-plane shuffle/unshuffle.
//!
//! Pure buffer-in / buffer-out: no I/O, no codecs, no dependencies. Hand-written AVX2 (x86_64,
//! runtime-detected), NEON (aarch64) and `simd128` (wasm32, compile-time) kernels back the hot
//! paths; every operation has a scalar fallback with bit-identical results.
//!
//! | module | what |
//! |--------|------|
//! | [`predictor2`] | in-place decode/encode of horizontal differencing for 1/2/4/8-byte samples, either byte order |
//! | [`predictor3`] | floating-point predictor decode to `f32`/`f64`/`f16` and encode from them |
//! | [`shuffle`]    | 2/4/8-byte plane shuffle and unshuffle |
//! | [`f16_to_f32`], [`f32_to_f16_bits`] | IEEE binary16 conversion helpers |
//!
//! # Quickstart
//!
//! ```
//! use tiff_predictor::{predictor3, TileLayout};
//!
//! // A 4x2 single-band f32 tile.
//! let layout = TileLayout::new(4, 2, 1);
//! let pixels: Vec<f32> = (0..8).map(|i| i as f32 * 0.5 - 1.0).collect();
//!
//! // Encode to the bytes a Predictor-3 TIFF tile stores (before compression)...
//! let mut tile = vec![0u8; 4 * 2 * 4];
//! predictor3::encode_f32(&pixels, layout, &mut tile)?;
//!
//! // ...and decode them back.
//! let mut decoded = vec![0f32; 8];
//! predictor3::decode_f32(&tile, layout, &mut decoded)?;
//! assert_eq!(decoded, pixels);
//! # Ok::<(), tiff_predictor::Error>(())
//! ```

//!
//! # Features
//!
//! * `std` (default): enables runtime AVX2 detection on `x86_64`. Without it the crate is
//!   `#![no_std]` (it still needs `alloc` for Predictor 3 scratch), and AVX2 kernels are used
//!   only when the build enables `target-feature=+avx2`.
//!
//! # Safety
//!
//! The vector kernels use `unsafe` intrinsics; every block carries a `// SAFETY:` comment
//! (enforced by `clippy::undocumented_unsafe_blocks`), loads and stores are unaligned, and every
//! kernel is tested bit-for-bit against its scalar counterpart, including misaligned subslices.

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

mod error;
mod half;
mod layout;
pub mod predictor2;
pub mod predictor3;
mod rows;
pub mod shuffle;
mod simd;

pub use error::{Error, Result};
pub use half::{f16_to_f32, f32_to_f16_bits};
pub use layout::{ByteOrder, TileLayout};

#[cfg(test)]
mod tests;

/// Compiles and runs the README quickstart as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
