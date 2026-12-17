//! Single-band decode and normalization. Run with cargo bench --bench f32_stats.
//!
//! Both paths reuse raw and output buffers. Restore identical input before
//! timing, then measure one tile including normalization. The shared allocator
//! asserts zero allocations per timed call. Throughput uses input bytes and
//! the median of 151 calls after one warmup.
//!
//! Two-pass P1 and P3 materialize f32 samples before a scalar scan. P2
//! reconstructs bytes in place before the SIMD-capable P1 copy and scan.
//! These compare complete implementations, so scan speed also affects ratios.
//! On ARM, P3 with_stats reduces each row after decoding. On AVX2 it fuses
//! reconstruction and reduction in registers.
//!
//! Apple M5 (10 cores), macOS, rustc 1.95.0, default bench profile.
//! Native arm64 with no RUSTFLAGS. The second run uses Rosetta and compile-time
//! AVX2 dispatch, so its rates describe translation on this Mac only.
//!
//! ```sh
//! cargo bench --bench f32_stats
//! RUSTFLAGS="-C target-feature=+avx2" cargo bench --target x86_64-apple-darwin --no-default-features --bench f32_stats
//! ```
//!
//! GiB/s (with_stats / two_pass)
//!
//! | Target | Tile | P1 | P2 | P3 |
//! |--------|------|----|----|----|
//! | NEON | 512x512 | 15.68 / 2.90 | 9.75 / 10.23 | 1.19 / 2.43 |
//! | NEON | 513x512 | 14.22 / 2.71 | 9.29 / 9.70 | 1.19 / 2.51 |
//! | AVX2 (Rosetta) | 512x512 | 2.98 / 2.35 | 1.10 / 0.91 | 1.17 / 0.99 |
//! | AVX2 (Rosetta) | 513x512 | 2.97 / 2.35 | 1.12 / 0.93 | 1.16 / 1.01 |
mod common;

use common::{gib_per_sec, measure_with_setup};
use deltiff::{
    ByteOrder::Little, F32Stats, Layout, SampleWidth::Four, predictor2, predictor3, stats,
};
use std::hint::black_box;

const NODATA: f32 = -9999.;

fn reduce(dst: &mut [f32]) -> F32Stats {
    let mut acc = F32Stats::EMPTY;
    for v in dst {
        if v.is_nan() || *v == NODATA {
            *v = f32::NAN;
            acc.any_nodata = true;
        } else {
            acc.any_valid = true;
            if v.total_cmp(&acc.min).is_lt() {
                acc.min = *v;
            }
            if v.total_cmp(&acc.max).is_gt() {
                acc.max = *v;
            }
        }
    }
    acc
}

fn main() {
    let rounds = if cfg!(debug_assertions) { 3 } else { 151 };
    for width in [512, 513] {
        let layout = Layout::new(width, 512, 1).unwrap();
        let samples: Vec<_> = (0..layout.sample_count())
            .map(|i| {
                if i % 29 == 0 {
                    NODATA
                } else {
                    (i % width) as f32 * 0.051
                }
            })
            .collect();
        let mut expected = samples.clone();
        let reference = reduce(&mut expected);
        let mut raw = vec![0; samples.len() * 4];
        let mut dst = vec![0.; samples.len()];
        for predictor in 1..=3 {
            let mut input: Vec<_> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
            match predictor {
                1 => (),
                2 => predictor2::encode_in_place(&mut input, layout, Four, Little).unwrap(),
                _ => predictor3::encode_from_planar(
                    &samples,
                    layout,
                    &mut input,
                    &mut vec![0; width * 4],
                )
                .unwrap(),
            }
            for fused in [true, false] {
                let mut result = F32Stats::EMPTY;
                let dt = measure_with_setup(
                    rounds,
                    &mut raw,
                    |raw| raw.copy_from_slice(&input),
                    |raw| {
                        let raw = black_box(raw.as_mut_slice());
                        let out = black_box(dst.as_mut_slice());
                        let nd = Some(NODATA);
                        result = match (predictor, fused) {
                            (1, true) => stats::copy_f32_le_with_stats(raw, out, nd).unwrap(),
                            (2, true) => stats::decode_f32_predictor2_with_stats(
                                raw, layout, Little, nd, out,
                            )
                            .unwrap(),
                            (_, true) => {
                                let mut band = [F32Stats::EMPTY];
                                stats::decode_f32_predictor3_to_planar_with_stats(
                                    raw,
                                    layout,
                                    nd,
                                    &mut [out],
                                    &mut band,
                                )
                                .unwrap();
                                band[0]
                            }
                            (1, false) => {
                                for (v, bytes) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                                    *v = f32::from_le_bytes(*bytes);
                                }
                                reduce(black_box(out))
                            }
                            (2, false) => {
                                predictor2::decode_in_place(raw, layout, Four, Little).unwrap();
                                // The decoded little-endian tile can use the SIMD P1 scanner.
                                stats::copy_f32_le_with_stats(black_box(raw), out, nd).unwrap()
                            }
                            (_, false) => {
                                predictor3::decode_to_planar_in_place(raw, layout, out).unwrap();
                                reduce(black_box(out))
                            }
                        };
                        black_box(out);
                        result
                    },
                );
                assert_eq!(reference, result);
                assert!(
                    dst.iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                let mode = if fused { "with_stats" } else { "two_pass" };
                println!(
                    "{width}x512 P{predictor} {mode}: median={} ns {:.2} GiB/s",
                    dt.as_nanos(),
                    gib_per_sec(input.len(), dt)
                );
            }
        }
    }
}
