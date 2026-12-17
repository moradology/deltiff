# `deltiff`

The TIFF predictors `tiff` keeps private, including Predictor 3 encoding it doesn't support. Zero allocations, AVX2/NEON/wasm128.

SIMD-accelerated TIFF Predictor 2 (horizontal differencing), Predictor 3 (floating-point byte-plane differencing), and 2/4/8-byte plane shuffle/unshuffle, plus optional fused `f32` nodata normalization and min/max statistics during decode. The API is buffer-in / buffer-out with no I/O and no codecs. The crate has zero dependencies, runs on `no_std` without an allocator, and every SIMD kernel has a bit-identical scalar fallback.

Extracted from [cogzilla](https://github.com/moradology/cogzilla).

## Example

```rust
use deltiff::{ByteOrder, Layout, SampleWidth, predictor2, predictor3};

fn main() -> Result<(), deltiff::Error> {
    // Predictor 2: undo horizontal differencing in place on a 4x1 RGB u8 tile.
    let mut rgb = [10u8, 20, 30, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    predictor2::decode_in_place(&mut rgb, Layout::new(4, 1, 3)?, SampleWidth::One, ByteOrder::Little)?;
    assert_eq!(rgb, [10, 20, 30, 11, 21, 31, 12, 22, 32, 13, 23, 33]);

    // Predictor 3: decode an f32 tile to band-planar values, using the tile buffer as
    // working space (no scratch allocation). binary32 [1.0, 2.0] encoded:
    let layout = Layout::planar(2, 1)?;
    let mut tile = [0x3F, 0x01, 0x40, 0x80, 0x00, 0x00, 0x00, 0x00];
    let mut out = [0f32; 2];
    predictor3::decode_to_planar_in_place(&mut tile, layout, &mut out)?;
    assert_eq!(out, [1.0, 2.0]);

    // Streaming: decode one row at a time with a hoisted codec.
    let codec = predictor2::RowCodec::new(Layout::row(4, 1)?, SampleWidth::One, ByteOrder::Little);
    let mut row = [1u8, 1, 1, 1];
    codec.decode_row_in_place(&mut row)?;
    assert_eq!(row, [1, 2, 3, 4]);
    Ok(())
}
```

## Layout and API

| Item | API |
| :--- | :--- |
| `predictor2` | `decode_in_place`, `encode_in_place`, `decode_row_in_place`, `encode_row_in_place`, `RowCodec` on chunky `&mut [u8]` (`SampleWidth::{One,Two,Four,Eight}`, either `ByteOrder`, any stride) |
| `predictor3` | `decode_to_planar`, `decode_to_planar_in_place`, `decode_chunky_into`, `decode_chunky_in_place`, `encode_from_planar`, `encode_chunky_in_place`, plus row-wise `decode_row_to_planar`, `decode_row_to_planar_in_place`, `decode_row_chunky_in_place`, `encode_row_from_planar`, `encode_row_chunky_in_place`, `RowCodec` (generic over `FloatSample`: `f32`, `f64`, `u16` binary16 bits), `ChunkyRowCodec`, `scratch_len` |
| `shuffle` | `shuffle_bytes`, `unshuffle_bytes`, `shuffle_planes::<N>`, `unshuffle_planes::<N>`, hoisted `Codec` (exact lengths; AVX2 / NEON / wasm128 / L1-tiled kernels for 2/4/8) |
| `stats` | `copy_f32_le_with_stats` (Predictor 1 / no predictor), `decode_f32_predictor2_with_stats` (single band, either `ByteOrder`), `decode_f32_predictor3_to_planar_with_stats` (any band count, per-band output slices and `F32Stats`) |
| root | `F32Stats`, `Layout`, `TileDims`, `SampleWidth`, `FloatWidth`, `ByteOrder`, `BufferRole`, `Error`, `Result`, `f16_to_f32`, `f32_to_f16_bits` |

**Validated layout:** `Layout::new(width, height, samples_per_pixel)`, `Layout::planar(width, height)` (`samples_per_pixel = 1`), `Layout::row(width, samples_per_pixel)`, and named `Layout::from_dims(TileDims { width, height, samples_per_pixel })` reject `samples_per_pixel == 0` (`Error::ZeroSamplesPerPixel`) and any size that would overflow `usize` (`Error::LayoutOverflow`), so every derived `const` size (`row_bytes`, `byte_len`, `float_row_bytes`, `float_byte_len`) is infallible. Zero width or height is a valid empty tile.

**Note on Predictor 3 layout:** typed Predictor 3 buffers are **band-planar** (`dst[band * width * height + y * width + x]`), not pixel-interleaved; `encode_chunky_in_place` and `decode_chunky_in_place` work on raw chunky TIFF bytes in an explicit `ByteOrder` instead. NaN payloads, signed zeros, and subnormals round-trip bit-exactly.

For immutable Predictor 3 input, use `predictor3::decode_chunky_into(src, dst, layout, width, order, scratch)` or `ChunkyRowCodec::decode_row_into(src, dst, scratch)` to write directly into a separate chunky destination.

**Scratch memory:** `decode_to_planar`, `decode_chunky_into`, `decode_chunky_in_place`, `encode_from_planar`, and `encode_chunky_in_place` (and their row counterparts) take one scanline of caller-supplied scratch, `predictor3::scratch_len(layout, width)` bytes; the crate never allocates. Every buffer, scratch included, is validated before any work is done (also for zero-area layouts), and a short buffer is reported as `Error::BufferTooSmall { buffer, needed, got }` identifying the failing `BufferRole` with all outputs unmodified.

**Fused statistics:** the `stats` functions decode `f32` samples and, in the same pass, replace `NaN` and the optional `nodata` value with `f32::NAN` and accumulate an `F32Stats { any_valid, any_nodata, min, max }` over the remaining samples. Infinities count as valid unless they match `nodata`. Start with `F32Stats::EMPTY` and use `stats = stats.merge(tile_stats)` to combine tiles for one band. The scanners use AVX2 on x86_64 and NEON on little-endian aarch64, with scalar fallbacks elsewhere. The AVX2 path fuses 1- and 3-band Predictor 3. `decode_f32_predictor3_to_planar_with_stats` uses `raw` as working storage, so `raw` is overwritten.

The scalar oracle in `tests/f32_stats.rs` requires exact sample bits after normalization
(including `f32::NAN` for invalid samples), both validity flags
and bit-exact extrema, including signed zeros. No ULP tolerance applies.
`F32Stats` has no count, sum or sum-of-squares fields.
Run `cargo bench --bench f32_stats` to compare P1 against a scalar reference
and P2/P3 against in-place decode followed by a SIMD-capable copy and scan.
The [allocation-checked benchmark](benches/f32_stats.rs) reports native Apple M5
NEON results. Measure AVX2 natively on x86_64.

## SIMD status

| Operation | AVX2 | NEON | wasm128 |
| :--- | :---: | :---: | :---: |
| P2 decode `u8` (1, 3 & 4 spp) | yes | yes | yes |
| P2 decode LE `u16` / `u32` (1 spp) | yes | yes | yes |
| P2 encode LE 1/2/4/8-byte (1 spp), `u8` ×3/×4 | yes | yes | scalar |
| P3 decode `f32` / `f64` / `f16` (1 band) | yes | yes | yes |
| P3 decode `f32` (3-band fused deinterleave) | yes | yes | scalar transpose |
| P3 decode `f32` (4-band fused deinterleave) | scalar transpose | yes | scalar transpose |
| P3 encode `f32` | yes | yes | scalar |
| P3 encode `f16` / `f64` | scalar shuffle | yes | scalar |
| `unshuffle_{planes,bytes}` (2/4/8) | yes | L1-tiled autovec | yes |
| `shuffle_{planes,bytes}` (2/4/8) | yes (4) | yes (2, 4, 8) | scalar |

**Verification:** CI runs the full test suite natively on x86_64 (AVX2) and `ubuntu-24.04-arm` (NEON), under wasmtime on `wasm32-wasip1` with `simd128`, and repeats each native and wasm run with `RUSTFLAGS="--cfg deltiff_force_scalar"` as a scalar control. Every vector kernel is also compared bit-for-bit against its scalar counterpart on misaligned subslices with every tail length. A pinned `libtiff` differential oracle ([`oracle/`](oracle), [`tests/libtiff_oracle.rs`](tests/libtiff_oracle.rs), [`.github/workflows/oracle.yml`](.github/workflows/oracle.yml)) verifies both decode and encode byte-for-byte against `libtiff` on every push and PR. The scalar path runs under Miri, and two `cargo-fuzz` targets (`p2_layout`, `p3_planes`; see [`fuzz/`](fuzz)) get a short smoke run on both architectures.

## Features and MSRV

* `std` (default): runtime AVX2 detection on x86_64. With `default-features = false` the crate is `#![no_std]` and needs no allocator; AVX2 is then used only if the build enables `-C target-feature=+avx2`. NEON (aarch64) and `simd128` (wasm32) are selected at compile time either way.
* MSRV: Rust 1.88, checked in CI.
* `unsafe` is used in two places: the SIMD kernels (in `simd`, `rows`, `shuffle`, and `stats`), which use unaligned loads and stores, and three `core::slice::from_raw_parts` calls in `predictor3` that view `&[f32]`, `&[f64]`, and `&[u16]` sample slices as little-endian bytes on little-endian targets for the zero-copy encode path (std has no safe zero-cost API for this, and the crate has no dependencies). The public API is entirely safe. `clippy::undocumented_unsafe_blocks` is set to `deny` in `Cargo.toml`, so each `unsafe` block is expected to carry a `// SAFETY:` comment; this is checked by clippy in CI rather than guaranteed by the type system.

## What this is not

No TIFF container parser, no DEFLATE/ZSTD compression, no sub-byte unpacking, and no complex-float types. Fused statistics (the public `stats` module) cover `f32` only.

## Releasing

See [RELEASING.md](RELEASING.md).

## License

[MIT](LICENSE)
