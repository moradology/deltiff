//! Single-band decode and normalization. Run with cargo bench --bench f32_stats.
//!
//! Both paths reuse raw and output buffers. Restore identical input before
//! timing, then measure one tile including normalization. The shared allocator
//! asserts zero allocations per timed call. Throughput uses input bytes and
//! the median of 151 calls after one warmup.
//!
//! P1 has no predictor to decode. Its scalar reference copies samples to
//! f32 before a scalar scan. P2 and P3 two-pass baselines decode in place
//! and then use the same SIMD-capable copy_f32_le_with_stats scan.
//!
//! On NEON, single-band P3 with_stats decodes each row and then calls
//! scalar record_checked per sample. It was slower here than decoding the
//! tile and scanning with SIMD. AVX2 fuses reconstruction and reduction in
//! registers. Measure AVX2 natively on x86_64.
//!
//! Apple M5, macOS, native arm64 NEON, rustc 1.95.0, default bench profile
//! without RUSTFLAGS. Rates in GiB/s, with_stats first in each pair.
//!
//! | Tile | P1 vs scalar reference | P2 vs two-pass | P3 vs two-pass |
//! |------|------------------------|----------------|----------------|
//! | 512x512 | 12.91 / 2.16 | 8.47 / 8.40 | 0.98 / 5.65 |
//! | 513x512 | 12.11 / 2.03 | 8.10 / 8.29 | 0.98 / 5.60 |
mod common;

use common::{gib_per_sec, measure_with_setup};
use deltiff::{
    ByteOrder::Little, F32Stats, FloatWidth::F32, Layout, SampleWidth::Four, predictor2,
    predictor3, stats,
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
        let mut scratch = vec![0; predictor3::scratch_len(layout, F32)];
        for predictor in 1..=3 {
            let mut input: Vec<_> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
            match predictor {
                1 => (),
                2 => predictor2::encode_in_place(&mut input, layout, Four, Little).unwrap(),
                _ => predictor3::encode_from_planar(&samples, layout, &mut input, &mut scratch)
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
                            (_, false) => {
                                if predictor == 2 {
                                    predictor2::decode_in_place(raw, layout, Four, Little).unwrap();
                                } else {
                                    predictor3::decode_chunky_in_place(
                                        raw,
                                        layout,
                                        F32,
                                        Little,
                                        &mut scratch,
                                    )
                                    .unwrap();
                                }
                                stats::copy_f32_le_with_stats(black_box(raw), out, nd).unwrap()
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
                let mode = match (predictor, fused) {
                    (_, true) => "with_stats",
                    (1, false) => "scalar reference",
                    (_, false) => "two_pass",
                };
                println!(
                    "{width}x512 P{predictor} {mode}: median={} ns {:.2} GiB/s",
                    dt.as_nanos(),
                    gib_per_sec(input.len(), dt)
                );
            }
        }
    }
}
