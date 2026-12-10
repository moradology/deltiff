//! SIMD-accelerated TIFF **Predictor 2** (horizontal differencing) and **Predictor 3**
//! (floating-point byte-plane differencing), plus byte-plane shuffle/unshuffle.
//!
//! Pure buffer-in / buffer-out: no I/O, no codecs, no dependencies. Hand-written AVX2 (x86_64,
//! runtime-detected), NEON (aarch64) and `simd128` (wasm32, compile-time) kernels back the hot
//! paths; every operation has a scalar fallback with bit-identical results.
//!
//! | item | what |
//! |------|------|
//! | [`predictor2`] | whole-tile and row-wise in-place decode/encode of horizontal differencing (`RowCodec` for hoisted SIMD dispatch) |
//! | [`predictor3`] | whole-tile and row-wise floating-point predictor decode to band-planar `f32`/`f64`/binary16 and encode from them (`RowCodec`) |
//! | [`shuffle`]    | `N`-byte plane shuffle and unshuffle (vector kernels for 2/4/8) |
//! | [`Layout`], [`SampleWidth`], [`FloatWidth`], [`ByteOrder`] | validated tile/strip/scanline geometry and sample formats |
//! | [`f16_to_f32`], [`f32_to_f16_bits`] | IEEE binary16 conversion helpers |
//!
//! # Quickstart
//!
//! ```
//! use tiff_predictor::{predictor3, FloatWidth, Layout};
//!
//! // A 4x2 single-band f32 tile.
//! let layout = Layout::new(4, 2, 1)?;
//! let pixels: Vec<f32> = (0..8).map(|i| i as f32 * 0.5 - 1.0).collect();
//! // One scanline of scratch, reusable across tiles of the same width and band count.
//! let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
//!
//! // Encode to the bytes a Predictor-3 TIFF tile stores (before compression)...
//! let mut tile = vec![0u8; 4 * 2 * 4];
//! predictor3::encode_from_planar(&pixels, layout, &mut tile, &mut scratch)?;
//!
//! // ...and decode them back.
//! let mut decoded = vec![0f32; 8];
//! predictor3::decode_to_planar(&tile, layout, &mut decoded, &mut scratch)?;
//! assert_eq!(decoded, pixels);
//! # Ok::<(), tiff_predictor::Error>(())
//! ```
//!
//! # Features
//!
//! * `std` (default): enables runtime AVX2 detection on `x86_64`. Without it the crate is
//!   `#![no_std]` and needs no allocator, and AVX2 kernels are used only when the build enables
//!   `target-feature=+avx2`.
//!
//! # Safety
//!
//! The vector kernels use `unsafe` intrinsics; every block carries a `// SAFETY:` comment
//! (enforced by `clippy::undocumented_unsafe_blocks`), loads and stores are unaligned, and every
//! kernel is tested bit-for-bit against its scalar counterpart, including misaligned subslices.

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]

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
pub use layout::{ByteOrder, FloatWidth, Layout, SampleWidth};

#[cfg(test)]
mod tests;

/// Compiles and runs the README quickstart as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
