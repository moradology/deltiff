# `tiff-predictor`

**SIMD-accelerated TIFF Predictor 2 (horizontal differencing), Predictor 3 (floating-point byte-plane differencing), and 2/4/8-byte plane shuffle/unshuffle.** Pure buffer-in / buffer-out, zero dependencies, `no_std` + `alloc` capable. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io.

## Example

```rust
use tiff_predictor::{ByteOrder, TileLayout, predictor2, predictor3};

// Predictor 2: undo horizontal differencing in place on a 4x1 RGB u8 tile.
let layout = TileLayout::new(4, 1, 3);
let mut rgb = vec![10u8, 20, 30, 1, 1, 1, 1, 1, 1, 1, 1, 1];
predictor2::decode_in_place(&mut rgb, layout, 1, ByteOrder::Little).unwrap();
assert_eq!(rgb, [10, 20, 30, 11, 21, 31, 12, 22, 32, 13, 23, 33]);

// Predictor 3: float tile <-> predictor-encoded bytes.
let layout = TileLayout::new(4, 2, 1);
let pixels: Vec<f32> = (0..8).map(|i| i as f32 * 0.25).collect();
let mut tile = vec![0u8; 8 * 4];
predictor3::encode_f32(&pixels, layout, &mut tile).unwrap();

let mut decoded = vec![0f32; 8];
predictor3::decode_f32(&tile, layout, &mut decoded).unwrap();
assert_eq!(decoded, pixels);
```

## Layout and API

| Module | Functions |
| :--- | :--- |
| `predictor2` | `decode_in_place`, `encode_in_place` on `&mut [u8]` (1/2/4/8-byte widths, either `ByteOrder`, any stride) |
| `predictor3` | `decode_{f32,f64,f16,f16_bits}`, `*_in_place`, `encode_{f32,f64,f16,f16_bits}`, `encode_in_place`, `*_with_scratch`, `scratch_len` |
| `shuffle` | `shuffle_planes_{2,4,8}`, `unshuffle_planes_{2,4,8}` |
| root | `TileLayout`, `ByteOrder`, `Error`, `f16_to_f32`, `f32_to_f16_bits` |

**Note on Predictor 3 layout:** decoded Predictor 3 output is **band-planar** (`dst[band * width * height + y * width + x]`), not pixel-interleaved. NaN payloads, signed zeros, and subnormals round-trip bit-exactly.

**Scratch memory:** copying Predictor 3 decode and all Predictor 3 encodes need one scanline of scratch. The plain functions allocate it fallibly (returning `Error::AllocationFailed` rather than aborting) and only after every buffer length has been validated; the `*_with_scratch` variants take a caller-supplied buffer of `predictor3::scratch_len(layout, bytes_per_sample)` bytes and never allocate.

## SIMD status

| Operation | AVX2 | NEON | wasm128 |
| :--- | :---: | :---: | :---: |
| P2 decode `u8` (1 & 3 spp) | yes | yes | yes |
| P2 decode LE `u16` / `u32` (1 spp) | yes | yes | yes |
| P2 encode LE 1/2/4/8-byte (1 spp), `u8` ×3 | yes | yes | scalar |
| P3 decode `f32` (1 band) | yes | yes | yes |
| P3 decode `f32` (3-band fused deinterleave) | yes | yes | scalar transpose |
| P3 encode `f32` | yes | yes | scalar |
| `unshuffle_planes_{2,4,8}` | autovec | autovec | yes |
| `shuffle_planes_4` | yes | yes | scalar |

**Verification:** CI runs the full test suite natively on x86_64 (AVX2) and `ubuntu-24.04-arm` (NEON), under wasmtime on `wasm32-wasip1` with `simd128`, and repeats each run with `RUSTFLAGS="--cfg tiff_predictor_force_scalar"` as a scalar control. Every vector kernel is also compared bit-for-bit against its scalar counterpart on misaligned subslices with every tail length. The scalar path runs under Miri, and two `cargo-fuzz` targets (`p2_layout`, `p3_planes`; see [`fuzz/`](fuzz)) get a short smoke run on both architectures. The libtiff byte-for-byte oracle is not wired up yet.

## Features and MSRV

* `std` (default): runtime AVX2 detection on x86_64. With `default-features = false` the crate is `#![no_std]` and needs only `alloc`; AVX2 is then used only if the build enables `-C target-feature=+avx2`. NEON (aarch64) and `simd128` (wasm32) are selected at compile time either way.
* MSRV: Rust 1.88, checked in CI.
* Every `unsafe` block carries a `// SAFETY:` comment, enforced by `clippy::undocumented_unsafe_blocks`.

## What this is not

No TIFF container parser (see `cog-header`), no DEFLATE/ZSTD compression, no sub-byte unpacking, no complex-float types, and no nodata/statistics fusion.

## License

[MIT](LICENSE)
