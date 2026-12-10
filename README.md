# `tiff-predictor`

**SIMD-accelerated TIFF Predictor 2 (horizontal differencing), Predictor 3 (floating-point byte-plane differencing), and 2/4/8-byte plane shuffle/unshuffle.** Pure buffer-in / buffer-out, zero dependencies, `no_std` with no allocator. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io.

## Example

```rust
use tiff_predictor::{ByteOrder, FloatWidth, Layout, SampleWidth, predictor2, predictor3, shuffle};

fn main() -> Result<(), tiff_predictor::Error> {
    // Predictor 2: undo horizontal differencing in place on a 4x1 RGB u8 tile.
    let layout = Layout::new(4, 1, 3)?;
    let mut rgb = vec![10u8, 20, 30, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    predictor2::decode_in_place(&mut rgb, layout, SampleWidth::One, ByteOrder::Little)?;
    assert_eq!(rgb, [10, 20, 30, 11, 21, 31, 12, 22, 32, 13, 23, 33]);

    // Predictor 3: band-planar f32 tile <-> predictor-encoded bytes, with one scanline of
    // caller-owned scratch (reusable across tiles).
    let layout = Layout::new(4, 2, 1)?;
    let pixels: Vec<f32> = (0..8).map(|i| i as f32 * 0.25).collect();
    let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
    let mut tile = vec![0u8; 8 * 4];
    predictor3::encode_from_planar(&pixels, layout, &mut tile, &mut scratch)?;

    let mut decoded = vec![0f32; 8];
    predictor3::decode_to_planar(&tile, layout, &mut decoded, &mut scratch)?;
    assert_eq!(decoded, pixels);

    // Shuffle: exact-length byte-plane split and merge.
    let mut planes = [[0u8; 2]; 4];
    let [p0, p1, p2, p3] = &mut planes;
    shuffle::shuffle_planes(&tile[..8], [p0, p1, p2, p3])?;
    let mut back = [0u8; 8];
    shuffle::unshuffle_planes(planes.each_ref().map(|p| &p[..]), &mut back)?;
    assert_eq!(back, tile[..8]);
    Ok(())
}
```

## Layout and API

| Item | API |
| :--- | :--- |
| `predictor2` | `decode_in_place`, `encode_in_place`, `decode_row_in_place`, `encode_row_in_place`, `RowCodec` on chunky `&mut [u8]` (`SampleWidth::{One,Two,Four,Eight}`, either `ByteOrder`, any stride) |
| `predictor3` | `decode_to_planar`, `decode_to_planar_in_place`, `encode_from_planar`, `encode_chunky_in_place`, plus row-wise `decode_row_to_planar`, `decode_row_to_planar_in_place`, `encode_row_from_planar`, `encode_row_chunky_in_place`, `RowCodec` (generic over `FloatSample`: `f32`, `f64`, `u16` binary16 bits), `scratch_len` |
| `shuffle` | `shuffle_planes::<N>`, `unshuffle_planes::<N>` (exact lengths; kernels for `N` = 2/4/8) |
| root | `Layout`, `SampleWidth`, `FloatWidth`, `ByteOrder`, `Error`, `Result`, `f16_to_f32`, `f32_to_f16_bits` |

**Validated layout:** `Layout::new(width, height, samples_per_pixel)` rejects `samples_per_pixel == 0` (`Error::ZeroSamplesPerPixel`) and any size that would overflow `usize` (`Error::LayoutOverflow`), so every derived size is infallible. Zero width or height is a valid empty tile.

**Note on Predictor 3 layout:** typed Predictor 3 buffers are **band-planar** (`dst[band * width * height + y * width + x]`), not pixel-interleaved; `encode_chunky_in_place` works on raw chunky TIFF bytes instead. NaN payloads, signed zeros, and subnormals round-trip bit-exactly.

**Scratch memory:** `decode_to_planar`, `encode_from_planar` and `encode_chunky_in_place` take one scanline of caller-supplied scratch, `predictor3::scratch_len(layout, width)` bytes; the crate never allocates. Every buffer, scratch included, is validated before any work is done (also for zero-area layouts), and a short buffer is reported as `Error::BufferTooSmall { needed, got }` with all outputs unmodified.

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
| `unshuffle_planes::<{2,4,8}>` | autovec | autovec | yes |
| `shuffle_planes::<{2,4,8}>` | yes (4) | yes (2, 4, 8) | scalar |

**Verification:** CI runs the full test suite natively on x86_64 (AVX2) and `ubuntu-24.04-arm` (NEON), under wasmtime on `wasm32-wasip1` with `simd128`, and repeats each run with `RUSTFLAGS="--cfg tiff_predictor_force_scalar"` as a scalar control. Every vector kernel is also compared bit-for-bit against its scalar counterpart on misaligned subslices with every tail length. The scalar path runs under Miri, and two `cargo-fuzz` targets (`p2_layout`, `p3_planes`; see [`fuzz/`](fuzz)) get a short smoke run on both architectures. The libtiff byte-for-byte oracle is not wired up yet.

## Features and MSRV

* `std` (default): runtime AVX2 detection on x86_64. With `default-features = false` the crate is `#![no_std]` and needs no allocator; AVX2 is then used only if the build enables `-C target-feature=+avx2`. NEON (aarch64) and `simd128` (wasm32) are selected at compile time either way.
* MSRV: Rust 1.88, checked in CI.
* Every `unsafe` block carries a `// SAFETY:` comment, enforced by `clippy::undocumented_unsafe_blocks`.

## What this is not

No TIFF container parser (see `cog-header`), no DEFLATE/ZSTD compression, no sub-byte unpacking, no complex-float types, and no nodata/statistics fusion.

## License

[MIT](LICENSE)
