//! Regression tests for #23: the fused `stats` decoders must validate every caller-supplied
//! buffer before mutating any of them, and must agree with a fully independent model.
//!
//! * Sentinel tests pre-fill `raw`, every destination band and every `F32Stats` slot, trigger
//!   each validation failure, and require all of them to come back bit-for-bit untouched.
//! * The oracle test never calls the crate's encoder: it builds TIFF Predictor 3 streams with
//!   its own scalar encoder, so the expectation is the original samples (normalized) and an
//!   independently reduced `F32Stats`, cross-checked against its own scalar decoder.

use deltiff::stats::{
    F32Stats, copy_f32_le_with_stats, decode_f32_predictor2_with_stats,
    decode_f32_predictor3_to_planar_with_stats,
};
use deltiff::{BufferRole, ByteOrder, Error, Layout};

// ---------------------------------------------------------------------------
// Independent TIFF Predictor 3 (f32) model
// ---------------------------------------------------------------------------

/// Encode pixel-interleaved `f32` samples as TIFF Predictor 3 (Technical Note 3): per row,
/// split samples into four big-endian byte planes (most significant first), then difference
/// every byte against the one `bands` bytes earlier across the whole row.
fn model_encode_p3(interleaved: &[f32], width: usize, height: usize, bands: usize) -> Vec<u8> {
    let spr = width * bands;
    let mut out = Vec::with_capacity(spr * 4 * height);
    for y in 0..height {
        let row = &interleaved[y * spr..(y + 1) * spr];
        let mut planes = Vec::with_capacity(spr * 4);
        for plane in 0..4 {
            planes.extend(row.iter().map(|v| v.to_bits().to_be_bytes()[plane]));
        }
        for i in (bands..planes.len()).rev() {
            planes[i] = planes[i].wrapping_sub(planes[i - bands]);
        }
        out.extend(planes);
    }
    out
}

/// Inverse of [`model_encode_p3`], returning pixel-interleaved sample bit patterns.
fn model_decode_p3(encoded: &[u8], width: usize, height: usize, bands: usize) -> Vec<u32> {
    let spr = width * bands;
    let mut out = Vec::with_capacity(spr * height);
    if spr == 0 {
        return out;
    }
    for src_row in encoded[..spr * 4 * height].chunks_exact(spr * 4) {
        let mut row = src_row.to_vec();
        for i in bands..row.len() {
            row[i] = row[i].wrapping_add(row[i - bands]);
        }
        for s in 0..spr {
            out.push(
                (u32::from(row[s]) << 24)
                    | (u32::from(row[spr + s]) << 16)
                    | (u32::from(row[2 * spr + s]) << 8)
                    | u32::from(row[3 * spr + s]),
            );
        }
    }
    out
}

/// Scalar nodata/NaN classification + min/max reduction for one band.
#[derive(Debug)]
struct ModelStats {
    valid: usize,
    nodata: usize,
    min: f32,
    max: f32,
}

fn model_is_nodata(v: f32, nodata: Option<f32>) -> bool {
    // A NaN `nodata` adds nothing: NaN samples are always nodata. Comparison is by IEEE
    // equality, so `nodata = 0.0` also matches `-0.0`.
    v.is_nan() || nodata.is_some_and(|nd| nd == v)
}

fn model_reduce(band: impl Iterator<Item = f32>, nodata: Option<f32>) -> ModelStats {
    let mut st = ModelStats {
        valid: 0,
        nodata: 0,
        min: f32::INFINITY,
        max: f32::NEG_INFINITY,
    };
    for v in band {
        if model_is_nodata(v, nodata) {
            st.nodata += 1;
        } else {
            st.valid += 1;
            st.min = st.min.min(v);
            st.max = st.max.max(v);
        }
    }
    st
}

fn assert_stats_match(got: F32Stats, want: &ModelStats, ctx: &str) {
    assert_eq!(got.any_valid, want.valid > 0, "any_valid {ctx}");
    assert_eq!(got.any_nodata, want.nodata > 0, "any_nodata {ctx}");
    // min/max are compared by value: +0.0 and -0.0 are equal extrema, and the crate does
    // not promise which zero it reports.
    assert_eq!(got.min, want.min, "min {ctx}");
    assert_eq!(got.max, want.max, "max {ctx}");
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 32) as u32
    }
}

const NODATA: f32 = -9999.0;

fn gen_sample(rng: &mut SplitMix64) -> f32 {
    match rng.next_u32() % 20 {
        0 => NODATA,
        1 => f32::NAN,
        2 => f32::from_bits(0x7FC0_1234), // quiet NaN with payload
        3 => f32::from_bits(0xFF80_0001), // negative signalling NaN
        4 => 0.0,
        5 => -0.0,
        6 => f32::from_bits(1),           // smallest positive subnormal
        7 => f32::from_bits(0x8000_0001), // smallest negative subnormal
        8 => f32::from_bits(0x007F_FFFF), // largest subnormal
        9 => f32::INFINITY,
        10 => f32::NEG_INFINITY,
        11 => f32::MAX,
        12 => f32::MIN,
        13 => f32::MIN_POSITIVE,
        _ => (rng.next_u32() as i32) as f32 / (i32::MAX as f32) * 10_000.0,
    }
}

#[test]
fn predictor3_planar_stats_match_independent_encoder_decoder_and_reducer() {
    let mut rng = SplitMix64(0x0023_DE17_1FF5);
    let dims = [
        (1, 1),
        (1, 4),
        (3, 2),
        (5, 3),
        (7, 5),
        (9, 1),
        (15, 2),
        (17, 3),
        (31, 2),
        (33, 3),
        (67, 2),
    ];
    let nodata_modes = [
        None,
        Some(NODATA),
        Some(0.0),
        Some(f32::INFINITY),
        Some(f32::NAN),
    ];

    for bands in 1..=5usize {
        for &(w, h) in &dims {
            let pixels = w * h;
            let layout = Layout::new(w, h, bands).unwrap();
            for &nodata in &nodata_modes {
                let ctx = format!("bands={bands} {w}x{h} nodata={nodata:?}");
                let interleaved: Vec<f32> =
                    (0..pixels * bands).map(|_| gen_sample(&mut rng)).collect();
                let encoded = model_encode_p3(&interleaved, w, h, bands);

                // The model decoder must invert the model encoder bit-exactly.
                let model_bits = model_decode_p3(&encoded, w, h, bands);
                assert!(
                    model_bits
                        .iter()
                        .zip(&interleaved)
                        .all(|(&m, v)| m == v.to_bits()),
                    "model round trip {ctx}"
                );

                // Oversized, dirty outputs: tails must survive and stale stats must be reset.
                let mut raw = encoded.clone();
                let mut storage = vec![vec![f32::from_bits(0xDEAD_BEEF); pixels + 3]; bands];
                let mut slices: Vec<&mut [f32]> =
                    storage.iter_mut().map(Vec::as_mut_slice).collect();
                let mut stale = F32Stats::EMPTY;
                stale.any_valid = true;
                stale.any_nodata = true;
                stale.min = -1.0e30;
                stale.max = 1.0e30;
                let mut stats = vec![stale; bands + 1];
                decode_f32_predictor3_to_planar_with_stats(
                    &mut raw,
                    layout,
                    nodata,
                    &mut slices,
                    &mut stats,
                )
                .unwrap_or_else(|e| panic!("decode failed {ctx}: {e:?}"));

                assert_eq!(stats[bands], stale, "extra stats slot touched {ctx}");
                for b in 0..bands {
                    let band = |px: usize| f32::from_bits(model_bits[px * bands + b]);
                    let want = model_reduce((0..pixels).map(band), nodata);
                    assert_stats_match(stats[b], &want, &format!("{ctx} band={b}"));
                    for (px, &got) in storage[b][..pixels].iter().enumerate() {
                        let src = band(px);
                        if model_is_nodata(src, nodata) {
                            assert!(got.is_nan(), "{ctx} band={b} px={px}: {got} not NaN");
                        } else {
                            assert_eq!(got.to_bits(), src.to_bits(), "{ctx} band={b} px={px}");
                        }
                    }
                    assert!(
                        storage[b][pixels..]
                            .iter()
                            .all(|v| v.to_bits() == 0xDEAD_BEEF),
                        "dst tail touched {ctx} band={b}"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sentinel tests: errors leave every caller-owned buffer untouched
// ---------------------------------------------------------------------------

const DST_SENTINEL: u32 = 0x7FC5_A5A5; // NaN payload: never equal by value, only by bits
const RAW_SENTINEL: u8 = 0xA7;

fn sentinel_stats(i: usize) -> F32Stats {
    let mut stats = F32Stats::EMPTY;
    stats.any_valid = true;
    stats.any_nodata = i.is_multiple_of(2);
    stats.min = f32::from_bits(0x7FC0_0BAD + i as u32);
    stats.max = -123.5 - i as f32;
    stats
}

fn stats_bits(s: &F32Stats) -> (bool, bool, u32, u32) {
    (s.any_valid, s.any_nodata, s.min.to_bits(), s.max.to_bits())
}

/// Run the Predictor 3 stats decoder on sentinel-filled buffers of the given lengths and
/// require `expected` plus bit-for-bit untouched `raw`, bands and stats.
fn assert_p3_rejects_untouched(
    layout: Layout,
    raw_len: usize,
    band_lens: &[usize],
    stats_len: usize,
    expected: Error,
) {
    let ctx = format!("{layout:?} raw={raw_len} bands={band_lens:?} stats={stats_len}");
    for nodata in [None, Some(NODATA)] {
        let mut raw = vec![RAW_SENTINEL; raw_len];
        let mut storage: Vec<Vec<f32>> = band_lens
            .iter()
            .map(|&n| vec![f32::from_bits(DST_SENTINEL); n])
            .collect();
        let mut slices: Vec<&mut [f32]> = storage.iter_mut().map(Vec::as_mut_slice).collect();
        let mut stats: Vec<F32Stats> = (0..stats_len).map(sentinel_stats).collect();

        let got = decode_f32_predictor3_to_planar_with_stats(
            &mut raw,
            layout,
            nodata,
            &mut slices,
            &mut stats,
        );
        assert_eq!(got, Err(expected), "{ctx}");

        assert!(raw.iter().all(|&b| b == RAW_SENTINEL), "raw touched {ctx}");
        for (b, (band, &len)) in storage.iter().zip(band_lens).enumerate() {
            assert_eq!(band.len(), len);
            assert!(
                band.iter().all(|v| v.to_bits() == DST_SENTINEL),
                "dst band {b} touched {ctx}"
            );
        }
        for (i, s) in stats.iter().enumerate() {
            assert_eq!(
                stats_bits(s),
                stats_bits(&sentinel_stats(i)),
                "stats[{i}] touched {ctx}"
            );
        }
    }
}

const SENTINEL_DIMS: [(usize, usize); 5] = [(1, 1), (5, 3), (8, 2), (17, 2), (33, 1)];

#[test]
fn predictor3_stats_short_band_k_leaves_all_bands_and_stats_untouched() {
    for bands in 1..=5usize {
        for (w, h) in SENTINEL_DIMS {
            let layout = Layout::new(w, h, bands).unwrap();
            let pixels = w * h;
            let raw_len = pixels * bands * 4;
            for k in 0..bands {
                for short in [0, pixels / 2, pixels - 1] {
                    // Only band k short (the #23 scenario for k > 0), then k and all later.
                    for tail_short in [false, true] {
                        let lens: Vec<usize> = (0..bands)
                            .map(|b| {
                                if b == k || (tail_short && b > k) {
                                    short
                                } else {
                                    pixels + b
                                }
                            })
                            .collect();
                        assert_p3_rejects_untouched(
                            layout,
                            raw_len,
                            &lens,
                            bands,
                            Error::BufferTooSmall {
                                buffer: BufferRole::Output,
                                needed: pixels,
                                got: short,
                            },
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn predictor3_stats_too_few_stats_or_bands_leaves_everything_untouched() {
    for bands in 1..=5usize {
        for (w, h) in SENTINEL_DIMS {
            let layout = Layout::new(w, h, bands).unwrap();
            let pixels = w * h;
            let raw_len = pixels * bands * 4;
            for have in 0..bands {
                let too_few = Error::BufferTooSmall {
                    buffer: BufferRole::Output,
                    needed: bands,
                    got: have,
                };
                // stats.len() < bands, all bands present and large enough.
                assert_p3_rejects_untouched(layout, raw_len, &vec![pixels; bands], have, too_few);
                // dst_bands.len() < bands.
                assert_p3_rejects_untouched(layout, raw_len, &vec![pixels; have], bands, too_few);
                // Both short at once, with the bands that are present also too small.
                assert_p3_rejects_untouched(layout, raw_len, &vec![0; have], have, too_few);
            }
        }
    }
}

#[test]
fn predictor3_stats_short_or_misaligned_raw_leaves_everything_untouched() {
    for bands in 1..=5usize {
        for (w, h) in SENTINEL_DIMS {
            let layout = Layout::new(w, h, bands).unwrap();
            let pixels = w * h;
            let needed = pixels * bands * 4;
            let row_bytes = w * bands * 4;
            // Empty, one byte short, a whole row short, and lengths that are not a multiple
            // of the sample size / row size.
            let mut short_lens = vec![0, needed - 1, needed - row_bytes, needed - 3, needed / 2];
            short_lens.dedup();
            for raw_len in short_lens {
                let err = Error::BufferTooSmall {
                    buffer: BufferRole::Input,
                    needed,
                    got: raw_len,
                };
                assert_p3_rejects_untouched(layout, raw_len, &vec![pixels; bands], bands, err);
                // A short `raw` is reported first even when outputs are also inadequate.
                assert_p3_rejects_untouched(layout, raw_len, &vec![0; bands], bands - 1, err);
            }
        }
    }
}

#[test]
fn predictor3_stats_zero_area_layout_still_validates_counts_without_mutation() {
    for (w, h) in [(0, 0), (0, 4), (4, 0)] {
        let layout = Layout::new(w, h, 3).unwrap();
        let too_few = Error::BufferTooSmall {
            buffer: BufferRole::Output,
            needed: 3,
            got: 2,
        };
        assert_p3_rejects_untouched(layout, 0, &[0, 0, 0], 2, too_few);
        assert_p3_rejects_untouched(layout, 0, &[0, 0], 3, too_few);
    }
}

#[test]
fn copy_and_predictor2_stats_errors_leave_dst_untouched() {
    let untouched = |dst: &[f32]| dst.iter().all(|v| v.to_bits() == DST_SENTINEL);

    for n in [1usize, 4, 7, 8, 9, 33] {
        for src_len in [0, n * 4 - 1, n * 4 - 4] {
            let src = vec![RAW_SENTINEL; src_len];
            let short_src = Error::BufferTooSmall {
                buffer: BufferRole::Input,
                needed: n * 4,
                got: src_len,
            };
            let mut dst = vec![f32::from_bits(DST_SENTINEL); n];
            assert_eq!(
                copy_f32_le_with_stats(&src, &mut dst, Some(NODATA)),
                Err(short_src)
            );
            assert!(untouched(&dst), "copy n={n} src_len={src_len}");

            for order in [ByteOrder::Little, ByteOrder::Big] {
                let layout = Layout::new(n, 1, 1).unwrap();
                assert_eq!(
                    decode_f32_predictor2_with_stats(&src, layout, order, None, &mut dst),
                    Err(short_src)
                );
                assert!(untouched(&dst), "p2 n={n} src_len={src_len} {order:?}");
            }
        }

        for order in [ByteOrder::Little, ByteOrder::Big] {
            // Destination one sample short for a two-row tile.
            let layout = Layout::new(n, 2, 1).unwrap();
            let src = vec![RAW_SENTINEL; n * 2 * 4];
            let mut dst = vec![f32::from_bits(DST_SENTINEL); n * 2 - 1];
            assert_eq!(
                decode_f32_predictor2_with_stats(&src, layout, order, Some(NODATA), &mut dst),
                Err(Error::BufferTooSmall {
                    buffer: BufferRole::Output,
                    needed: n * 2,
                    got: n * 2 - 1,
                })
            );
            assert!(untouched(&dst), "p2 short dst n={n} {order:?}");

            // Multi-band layouts are rejected before any work.
            let layout = Layout::new(n, 2, 2).unwrap();
            let src = vec![RAW_SENTINEL; n * 2 * 2 * 4];
            let mut dst = vec![f32::from_bits(DST_SENTINEL); n * 2 * 2];
            assert!(
                decode_f32_predictor2_with_stats(&src, layout, order, None, &mut dst).is_err(),
                "p2 must reject samples_per_pixel != 1"
            );
            assert!(untouched(&dst), "p2 spp=2 n={n} {order:?}");
        }
    }
}
