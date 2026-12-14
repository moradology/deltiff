//! Always-run differential oracle for multiband `f32` Predictor 3 planar decode + stats
//! (`deltiff::stats::decode_f32_predictor3_to_planar_with_stats`, locking down #37).
//!
//! Compares the library decoder across 1..=5 bands, odd/unaligned/wide tile dimensions,
//! and seeded IEEE-754 edge values (normals, subnormals, signed zeros, infinities, NaNs,
//! and nodata sentinels) against an independent pure-scalar TIFF Predictor 3 + `F32Stats`
//! reference model.

use deltiff::stats::{F32Stats, decode_f32_predictor3_to_planar_with_stats};
use deltiff::{FloatWidth, Layout, predictor3};

const SEED: u64 = 2026_1213_0037;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

/// Independent pure-scalar TIFF Predictor 3 reference decoder + `F32Stats` reducer.
///
/// Per TIFF Technical Note 3: each row has `spr = width * bands` floating-point samples.
/// Bytes are stored in 4 big-endian byte planes `[b0_0..b0_{spr-1}, b1_0.., b2_0.., b3_0..]`
/// with horizontal byte-wise prefix-differencing across the entire `4 * spr`-byte row.
fn reference_decode_p3_planar_with_stats(
    encoded: &[u8],
    width: usize,
    height: usize,
    bands: usize,
    nodata: Option<f32>,
) -> (Vec<Vec<f32>>, Vec<F32Stats>) {
    let pixels = width * height;
    let spr = width * bands;
    let row_bytes = spr * 4;
    let finite_nodata = nodata.filter(|v| !v.is_nan());

    let mut out_bands = vec![vec![0.0f32; pixels]; bands];
    let mut out_stats = vec![F32Stats::EMPTY; bands];
    let mut row_buf = vec![0u8; row_bytes];

    for y in 0..height {
        let src_row = &encoded[y * row_bytes..(y + 1) * row_bytes];
        // 1. Horizontal byte-wise cumulative sum with stride = `bands` (TIFF Technical Note 3).
        row_buf.copy_from_slice(src_row);
        for i in bands..row_bytes {
            row_buf[i] = row_buf[i].wrapping_add(row_buf[i - bands]);
        }
        // 2. Unshuffle 4 big-endian byte planes back into interleaved f32 samples and deinterleave.
        for x in 0..width {
            for b in 0..bands {
                let sample_idx = x * bands + b;
                let bits = u32::from_be_bytes([
                    row_buf[sample_idx],
                    row_buf[spr + sample_idx],
                    row_buf[2 * spr + sample_idx],
                    row_buf[3 * spr + sample_idx],
                ]);
                let v = f32::from_bits(bits);
                let normalized = if v.is_nan() || finite_nodata == Some(v) {
                    out_stats[b].any_nodata = true;
                    f32::NAN
                } else {
                    out_stats[b].any_valid = true;
                    if v < out_stats[b].min {
                        out_stats[b].min = v;
                    }
                    if v > out_stats[b].max {
                        out_stats[b].max = v;
                    }
                    v
                };
                out_bands[b][y * width + x] = normalized;
            }
        }
    }
    (out_bands, out_stats)
}

fn gen_sample(rng: &mut SplitMix64, nodata_sentinel: f32) -> f32 {
    match rng.next_u32() % 16 {
        0 => nodata_sentinel,
        1 => f32::NAN,
        2 => f32::from_bits(0x7FC0_1234), // non-canonical quiet NaN
        3 => 0.0,
        4 => -0.0,
        5 => f32::from_bits(1),           // smallest positive subnormal
        6 => f32::from_bits(0x8000_0001), // smallest negative subnormal
        7 => f32::INFINITY,
        8 => f32::NEG_INFINITY,
        _ => {
            // Finite normal float in [-1e4, 1e4]
            (rng.next_u32() as i32) as f32 / (i32::MAX as f32) * 10_000.0
        }
    }
}

#[test]
fn multiband_predictor3_planar_stats_differential_oracle() {
    let mut rng = SplitMix64(SEED);
    let dims = [(1, 1), (3, 2), (7, 5), (17, 4), (33, 3)];
    let nodata_modes = [None, Some(-9999.0_f32), Some(0.0_f32), Some(f32::NAN)];

    for bands in (1..=5usize).chain([8]) {
        for &(w, h) in &dims {
            let layout = Layout::new(w, h, bands).expect("valid chunky layout");
            let pixels = w * h;

            for &nodata in &nodata_modes {
                let sentinel = nodata.filter(|v| !v.is_nan()).unwrap_or(-9999.0_f32);
                let mut planar_src = vec![0.0f32; pixels * bands];
                for v in &mut planar_src {
                    *v = gen_sample(&mut rng, sentinel);
                }

                let mut encoded = vec![0u8; layout.float_byte_len(FloatWidth::F32)];
                let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
                predictor3::encode_from_planar(&planar_src, layout, &mut encoded, &mut scratch)
                    .expect("encode_from_planar");

                let (ref_bands, ref_stats) =
                    reference_decode_p3_planar_with_stats(&encoded, w, h, bands, nodata);

                let mut raw_in_place = encoded.clone();
                let mut got_storage: Vec<Vec<f32>> =
                    (0..bands).map(|_| vec![0.0; pixels]).collect();
                let mut got_slices: Vec<&mut [f32]> =
                    got_storage.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut got_stats = vec![F32Stats::EMPTY; bands];

                decode_f32_predictor3_to_planar_with_stats(
                    &mut raw_in_place,
                    layout,
                    nodata,
                    &mut got_slices,
                    &mut got_stats,
                )
                .expect("decode_f32_predictor3_to_planar_with_stats");

                for b in 0..bands {
                    assert_eq!(
                        got_stats[b], ref_stats[b],
                        "stats mismatch bands={bands} {w}x{h} nodata={nodata:?} band={b}"
                    );
                    for p in 0..pixels {
                        let g = got_storage[b][p];
                        let r = ref_bands[b][p];
                        if r.is_nan() {
                            assert!(
                                g.is_nan(),
                                "expected NaN bands={bands} {w}x{h} nodata={nodata:?} band={b} px={p}: got={g}"
                            );
                        } else {
                            assert_eq!(
                                g.to_bits(),
                                r.to_bits(),
                                "bit mismatch bands={bands} {w}x{h} nodata={nodata:?} band={b} px={p}: got={g} ({:#010x}) want={r} ({:#010x})",
                                g.to_bits(),
                                r.to_bits()
                            );
                        }
                    }
                }
            }
        }
    }
}
