# tiff-predictor

SIMD-accelerated **TIFF Predictor 2** (horizontal differencing) and **Predictor 3**
(floating-point byte-plane differencing), plus 2/4/8-byte **byte-plane shuffle / unshuffle**.

Pure buffer-in / buffer-out. No I/O, no codecs, **zero dependencies**.

- **AVX2** (x86_64, runtime-detected), **NEON** (aarch64) and **wasm128** (`simd128`, compile-time)
  kernels, each with a scalar fallback that produces bit-identical results.
- Predictor 2: in-place decode/encode for 1/2/4/8-byte samples, little- or big-endian, any
  samples-per-pixel stride.
- Predictor 3: decode to `f32` / `f64` / `f16` (as `f32` or raw bits) and encode back; NaN
  payloads, signed zeros and subnormals round-trip bit-exactly.
- Byte-plane `shuffle_planes_{2,4,8}` / `unshuffle_planes_{2,4,8}` (Blosc / Zarr style).
- `f16_to_f32` / `f32_to_f16_bits` helpers.

```toml
[dependencies]
tiff-predictor = "0.1"
```

## Quickstart

```rust
use tiff_predictor::{predictor2, predictor3, ByteOrder, TileLayout};

// Predictor 2: undo horizontal differencing in place on a decompressed tile.
// 4x1 RGB u8 tile: 3 interleaved samples per pixel.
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

## API at a glance

| Module | Functions |
|--------|-----------|
| `predictor2` | `decode_in_place`, `encode_in_place` — `&mut [u8]`, widths 1/2/4/8, either `ByteOrder` |
| `predictor3` | `decode_{f32,f64,f16,f16_bits}` (`&[u8]` → `&mut [T]`), `…_in_place` variants that consume the input, `encode_{f32,f64,f16,f16_bits}` (`&[T]` → `&mut [u8]`), `encode_in_place` |
| `shuffle` | `shuffle_planes_{2,4,8}`, `unshuffle_planes_{2,4,8}` |
| root | `TileLayout`, `ByteOrder`, `Error`, `f16_to_f32`, `f32_to_f16_bits` |

Decoded Predictor 3 buffers are **band-planar** (`dst[band * width * height + y * width + x]`);
for single-band tiles that is plain row-major. See the `predictor3` module docs for details.

## SIMD coverage

| Operation | AVX2 | NEON | wasm128 |
|-----------|:----:|:----:|:-------:|
| P2 decode `u8` (1 and 3 samples/pixel) | ✓ | ✓ | ✓ |
| P2 decode LE `u16` / `u32` (1 sample/pixel) | ✓ | ✓ | ✓ |
| P2 encode LE 1/2/4/8-byte (1 sample/pixel), `u8` ×3 | ✓ | ✓ | scalar |
| P3 decode `f32` prefix-sum + plane transpose (1 band) | ✓ | ✓ | ✓ |
| P3 decode `f32` 3-band fused deinterleave | ✓ | ✓ | scalar transpose |
| P3 encode `f32` shuffle + differencing | ✓ | ✓ | scalar |
| `unshuffle_planes_{2,4,8}` | autovec | autovec | ✓ |
| `shuffle_planes_4` | ✓ | ✓ | scalar |

wasm128 kernels are used when compiled with `-C target-feature=+simd128`; otherwise the scalar
fallback is used.

## Origin

Extracted from the [cogzilla](https://github.com/moradology/cogzilla) COG decoder, with the
raster-slab and nodata-statistics fusion removed.

## License

MIT
