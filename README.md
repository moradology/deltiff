# `deltiff`

SIMD-accelerated TIFF Predictor 2 (horizontal differencing), Predictor 3 (floating-point byte-plane differencing), and 2/4/8-byte plane shuffle/unshuffle, plus optional fused `f32` nodata normalization and min/max statistics during decode. The API is buffer-in / buffer-out with no I/O and no codecs. The crate has zero dependencies, runs on `no_std` without an allocator, and every SIMD kernel has a bit-identical scalar fallback.

Extracted from [cogzilla](https://github.com/moradology/cogzilla).

## Example

```rust
use deltiff::{ByteOrder, FloatWidth, Layout, SampleWidth, predictor2, predictor3, shuffle};

fn main() -> Result<(), deltiff::Error> {
    // Predictor 2: undo horizontal differencing in place on a 4x1 RGB u8 tile.
    let layout = Layout::new(4, 1, 3)?;
    let mut rgb = vec![10u8, 20, 30, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    predictor2::decode_in_place(&mut rgb, layout, SampleWidth::One, ByteOrder::Little)?;
    assert_eq!(rgb, [10, 20, 30, 11, 21, 31, 12, 22, 32, 13, 23, 33]);

    // Predictor 3: band-planar f32 tile <-> predictor-encoded bytes, with one scanline of
    // caller-owned scratch (reusable across tiles).
    let layout = Layout::planar(4, 2)?;
    let pixels: Vec<f32> = (0..8).map(|i| i as f32 * 0.25).collect();
    let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
    let mut tile = vec![0u8; layout.float_byte_len(FloatWidth::F32)];
    predictor3::encode_from_planar(&pixels, layout, &mut tile, &mut scratch)?;

    let mut decoded = vec![0f32; 8];
    predictor3::decode_to_planar(&tile, layout, &mut decoded, &mut scratch)?;
    assert_eq!(decoded, pixels);

    // Shuffle: flat-buffer (or split-plane) byte-plane split and merge.
    let mut shuffled = [0u8; 8];
    shuffle::shuffle_bytes(&tile[..8], &mut shuffled, 4)?;
    let mut back = [0u8; 8];
    shuffle::unshuffle_bytes(&shuffled, &mut back, 4)?;
    assert_eq!(back, tile[..8]);

    // Fused stats: copy little-endian f32 samples, mapping nodata (-9999) and NaN to NaN.
    let raw: Vec<u8> = [1.5f32, -9999.0, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut out = [0f32; 3];
    let st = deltiff::stats::copy_f32_le_with_stats(&raw, &mut out, Some(-9999.0))?;
    assert!(st.any_valid && st.any_nodata && out[1].is_nan());
    assert_eq!((st.min, st.max), (1.5, 3.0));
    Ok(())
}
```

## Layout and API

| Item | API |
| :--- | :--- |
| `predictor2` | `decode_in_place`, `encode_in_place`, `decode_row_in_place`, `encode_row_in_place`, `RowCodec` on chunky `&mut [u8]` (`SampleWidth::{One,Two,Four,Eight}`, either `ByteOrder`, any stride) |
| `predictor3` | `decode_to_planar`, `decode_to_planar_in_place`, `decode_chunky_in_place`, `encode_from_planar`, `encode_chunky_in_place`, plus row-wise `decode_row_to_planar`, `decode_row_to_planar_in_place`, `decode_row_chunky_in_place`, `encode_row_from_planar`, `encode_row_chunky_in_place`, `RowCodec` (generic over `FloatSample`: `f32`, `f64`, `u16` binary16 bits), `ChunkyRowCodec`, `scratch_len` |
| `shuffle` | `shuffle_bytes`, `unshuffle_bytes`, `shuffle_planes::<N>`, `unshuffle_planes::<N>`, hoisted `Codec` (exact lengths; AVX2 / NEON / wasm128 / L1-tiled kernels for 2/4/8) |
| `stats` | `copy_f32_le_with_stats` (Predictor 1 / no predictor), `decode_f32_predictor2_with_stats` (single band, either `ByteOrder`), `decode_f32_predictor3_to_planar_with_stats` (any band count, per-band output slices and `F32Stats`) |
| root | `F32Stats`, `Layout`, `TileDims`, `SampleWidth`, `FloatWidth`, `ByteOrder`, `BufferRole`, `Error`, `Result`, `f16_to_f32`, `f32_to_f16_bits` |

**Validated layout:** `Layout::new(width, height, samples_per_pixel)`, `Layout::planar(width, height)` (`samples_per_pixel = 1`), `Layout::row(width, samples_per_pixel)`, and named `Layout::from_dims(TileDims { width, height, samples_per_pixel })` reject `samples_per_pixel == 0` (`Error::ZeroSamplesPerPixel`) and any size that would overflow `usize` (`Error::LayoutOverflow`), so every derived `const` size (`row_bytes`, `byte_len`, `float_row_bytes`, `float_byte_len`) is infallible. Zero width or height is a valid empty tile.

**Note on Predictor 3 layout:** typed Predictor 3 buffers are **band-planar** (`dst[band * width * height + y * width + x]`), not pixel-interleaved; `encode_chunky_in_place` and `decode_chunky_in_place` work on raw chunky TIFF bytes in an explicit `ByteOrder` instead. NaN payloads, signed zeros, and subnormals round-trip bit-exactly.

**Scratch memory:** `decode_to_planar`, `decode_chunky_in_place`, `encode_from_planar`, and `encode_chunky_in_place` (and their row counterparts) take one scanline of caller-supplied scratch, `predictor3::scratch_len(layout, width)` bytes; the crate never allocates. Every buffer, scratch included, is validated before any work is done (also for zero-area layouts), and a short buffer is reported as `Error::BufferTooSmall { buffer, needed, got }` identifying the failing `BufferRole` with all outputs unmodified.

**Fused statistics:** the `stats` functions decode `f32` samples and, in the same pass, replace `NaN` and the optional `nodata` value with `f32::NAN` and accumulate an `F32Stats { any_valid, any_nodata, min, max }` over the remaining samples. They use AVX2 on x86_64 and NEON on little-endian aarch64, with scalar fallbacks elsewhere. The AVX2 path fuses 1- and 3-band Predictor 3. `decode_f32_predictor3_to_planar_with_stats` uses `raw` as working storage, so `raw` is overwritten.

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
* `unsafe` is confined to the SIMD kernels, which use unaligned loads and stores. The public API is entirely safe. Every `unsafe` block carries a `// SAFETY:` comment, enforced by `clippy::undocumented_unsafe_blocks`.

## What this is not

No TIFF container parser, no DEFLATE/ZSTD compression, no sub-byte unpacking, and no complex-float types. Fused statistics cover `f32` only.

## License

[MIT](LICENSE)

## Release verification

Run the [oracle workflow](https://github.com/moradology/deltiff/actions/workflows/oracle.yml)
manually on the candidate revision before tagging. Require a successful
**Verify release candidate** job on that same commit and its `v*` tag before
publishing. The job requires the independent comparison to pass and runs
`cargo publish --dry-run`. It does not publish.

Keep reference versions pinned and inputs reproducible. When updating a
reference, review fixture differences and document any tolerance or intentional
deviation alongside the comparison.
