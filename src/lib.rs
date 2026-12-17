//! SIMD-accelerated TIFF **Predictor 2** (horizontal differencing) and **Predictor 3**
//! (floating-point byte-plane differencing), plus byte-plane shuffle/unshuffle.
//!
//! Pure buffer-in / buffer-out: no I/O, no codecs, no dependencies. Hand-written AVX2 (x86_64,
//! runtime-detected), NEON (aarch64) and `simd128` (wasm32, compile-time) kernels back the hot
//! paths; every operation has a scalar fallback with bit-identical results.
//!
//! | item | what |
//! |------|------|
//! | [`Predictor2`] | horizontal differencing on chunky bytes, by tile or row |
//! | [`Predictor3`] | floating-point prediction on planar samples or chunky bytes, by tile or row |
//! | [`stats`] | fused `f32` nodata normalization and min/max statistics |
//! | [`shuffle`]    | `N`-byte plane and flat-buffer shuffle/unshuffle (AVX2 / NEON / wasm128 / L1-tiled kernels, hoisted `Codec`) |
//! | [`Layout`], [`TileDims`], [`SampleWidth`], [`FloatWidth`], [`ByteOrder`] | validated tile/strip/scanline geometry and sample formats |
//! | [`f16_to_f32`], [`f32_to_f16_bits`] | IEEE binary16 conversion helpers |
//!
//! # Quickstart
//!
//! ```
//! use deltiff::{Predictor3, FloatWidth, Layout};
//!
//! // A 4x2 single-band f32 tile.
//! let layout = Layout::planar(4, 2)?;
//! let pixels: Vec<f32> = (0..8).map(|i| i as f32 * 0.5 - 1.0).collect();
//! // One scanline of scratch, reusable across tiles of the same width and band count.
//! let codec = Predictor3::new(layout);
//! let mut scratch = vec![0u8; codec.scratch_len(FloatWidth::F32)];
//!
//! // Encode to the bytes a Predictor-3 TIFF tile stores (before compression)...
//! let mut tile = vec![0u8; layout.float_byte_len(FloatWidth::F32)];
//! codec.encode_from_planar(&pixels, &mut tile, &mut scratch)?;
//!
//! // ...and decode them back.
//! let mut decoded = vec![0f32; 8];
//! codec.decode_to_planar(&tile, &mut decoded, &mut scratch)?;
//! assert_eq!(decoded, pixels);
//! # Ok::<(), deltiff::Error>(())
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
//! The vector kernels use `unsafe` intrinsics, and `predictor3` uses three
//! `slice::from_raw_parts` calls to view `f32`/`f64`/`u16` samples as little-endian bytes on
//! little-endian targets. Every `unsafe` block carries a `// SAFETY:` comment
//! (enforced by `clippy::undocumented_unsafe_blocks`), loads and stores are unaligned, and every
//! kernel is tested bit-for-bit against its scalar counterpart, including misaligned subslices.

#![cfg_attr(not(any(feature = "std", test)), no_std)]

mod error;
mod half;
mod layout;
pub mod predictor2;
pub mod predictor3;
mod rows;
pub mod shuffle;
mod simd;
pub mod stats;

pub use error::{BufferRole, Error, Result};
pub use half::{f16_to_f32, f32_to_f16_bits};
pub use layout::{ByteOrder, FloatWidth, Layout, SampleWidth, TileDims};
pub use predictor2::Predictor2;
pub use predictor3::{ChunkyRowCodec, FloatSample, Predictor3};
pub use stats::F32Stats;

#[cfg(test)]
mod tests;

/// Compiles and runs the README quickstart as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
