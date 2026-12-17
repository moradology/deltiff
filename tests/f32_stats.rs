//! Compare all three fused decoders with independently encoded samples and scalar reductions.
use deltiff::{BufferRole, ByteOrder, Error, F32Stats, Layout, stats};

fn cases() -> Vec<(usize, usize, Option<f32>)> {
    // Pair widths, offsets and nodata settings under Miri instead of crossing
    // them. Keep every band count, both rows and the 16/32-pixel tails.
    if cfg!(miri) {
        return vec![(1, 1, Some(f32::NAN)), (17, 2, Some(-9999.)), (33, 3, None)];
    }
    let mut cases = Vec::new();
    for width in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 513] {
        for offset in 0..=3 {
            for nodata in [
                None,
                Some(-9999.),
                Some(f32::NAN),
                Some(0.),
                Some(f32::INFINITY),
            ] {
                cases.push((width, offset, nodata));
            }
        }
    }
    cases
}

fn verify_band(
    input: &[f32],
    nodata: Option<f32>,
    decoded: &[f32],
    stats: F32Stats,
    context: std::fmt::Arguments<'_>,
) {
    assert_eq!(decoded.len(), input.len());
    let mut expected = F32Stats::EMPTY;
    let mut valid = 0;
    for (i, (&v, &got)) in input.iter().zip(decoded).enumerate() {
        if v.is_nan() || Some(v) == nodata {
            assert_eq!(got.to_bits(), f32::NAN.to_bits(), "{context} sample {i}");
            expected.any_nodata = true;
        } else {
            assert_eq!(got.to_bits(), v.to_bits(), "{context} sample {i}");
            valid += 1;
            // f32::min/max and PartialEq don't distinguish zero signs reliably.
            if v < expected.min || (v == 0.0 && expected.min == 0.0 && v.is_sign_negative()) {
                expected.min = v;
            }
            if v > expected.max || (v == 0.0 && expected.max == 0.0 && v.is_sign_positive()) {
                expected.max = v;
            }
        }
    }
    // Counts are observable in the normalized output, not fields of F32Stats.
    assert_eq!(
        decoded.iter().filter(|v| !v.is_nan()).count(),
        valid,
        "{context}"
    );
    expected.any_valid = valid != 0;
    assert_eq!(stats, expected, "{context}");
    assert_eq!(stats.min.to_bits(), expected.min.to_bits(), "{context} min");
    assert_eq!(stats.max.to_bits(), expected.max.to_bits(), "{context} max");
}

fn check_copy_and_p2(input: &[f32], width: usize, offset: usize, nodata: Option<f32>) {
    let layout = Layout::new(width, input.len() / width, 1).unwrap();
    let mut dst = vec![42.; input.len()];
    let mut raw = vec![0xa5; offset];
    raw.extend(input.iter().flat_map(|x| x.to_le_bytes()));
    let stat = stats::copy_f32_le_with_stats(&raw[offset..], &mut dst, nodata).unwrap();
    verify_band(
        input,
        nodata,
        &dst,
        stat,
        format_args!("copy width={width} offset={offset} nodata={nodata:?}"),
    );

    for order in [ByteOrder::Little, ByteOrder::Big] {
        let mut deltas = vec![0xa5; offset];
        for row in input.chunks_exact(width) {
            let mut prev = 0;
            for x in row {
                let delta = x.to_bits().wrapping_sub(prev);
                deltas.extend(match order {
                    ByteOrder::Little => delta.to_le_bytes(),
                    ByteOrder::Big => delta.to_be_bytes(),
                });
                prev = x.to_bits();
            }
        }
        dst.fill(42.);
        let stat = stats::decode_f32_predictor2_with_stats(
            &deltas[offset..],
            layout,
            order,
            nodata,
            &mut dst,
        )
        .unwrap();
        verify_band(
            input,
            nodata,
            &dst,
            stat,
            format_args!("P2 {order} width={width} offset={offset} nodata={nodata:?}"),
        );
    }
}

fn check_p3(input: &[Vec<f32>], width: usize, offset: usize, nodata: Option<f32>) {
    let bands = input.len();
    let pixels = input[0].len();
    let layout = Layout::new(width, pixels / width, bands).unwrap();
    let mut raw = vec![0xa5; offset];
    // P3 always stores MSB-first byte planes. The per-band differences
    // continue across plane boundaries and restart only at the next row.
    for row in (0..pixels).step_by(width) {
        let mut prev = vec![0u8; bands];
        for plane in 0..4 {
            for i in row..row + width {
                for (band, last) in input.iter().zip(&mut prev) {
                    let byte = band[i].to_be_bytes()[plane];
                    raw.push(byte.wrapping_sub(*last));
                    *last = byte;
                }
            }
        }
    }

    let mut dst = vec![vec![42.; pixels]; bands];
    let mut slices: Vec<_> = dst.iter_mut().map(Vec::as_mut_slice).collect();
    let mut stats = vec![F32Stats::EMPTY; bands];
    stats::decode_f32_predictor3_to_planar_with_stats(
        &mut raw[offset..],
        layout,
        nodata,
        &mut slices,
        &mut stats,
    )
    .unwrap();
    assert!(raw[..offset].iter().all(|&v| v == 0xa5));
    for b in 0..bands {
        verify_band(
            &input[b],
            nodata,
            &dst[b],
            stats[b],
            format_args!("P3 width={width} offset={offset} nodata={nodata:?} band={b}/{bands}"),
        );
    }
}

#[test]
fn signed_zero_extrema_survive_simd_lanes_and_scalar_tails() {
    for width in [9, 16, 33] {
        for first in [0.0f32, -0.0] {
            let mut input = vec![first; width];
            input[8..].fill(-first);
            check_copy_and_p2(&input, width, 1, None);
            check_p3(std::slice::from_ref(&input), width, 1, None);
            check_p3(
                &[input, vec![first; width], vec![-first; width]],
                width,
                1,
                None,
            );
        }
    }
}

#[test]
fn masked_lanes_preserve_raw_predictor_carry() {
    let nan = f32::from_bits(0xff80_0042);
    let tiny = f32::from_bits(1);
    for nodata in [Some(-0.0), Some(f32::NAN)] {
        check_copy_and_p2(&[0., -0., nan, nan, -0., 0., nan, -0., nan], 9, 3, nodata);
        check_copy_and_p2(
            &[nan, tiny, nan, nan, -tiny, nan, nan, nan, tiny],
            9,
            1,
            nodata,
        );
    }
}

#[test]
fn invalid_rows_preserve_a_single_valid_tail() {
    for width in [9, 17, 33] {
        let invalid: Vec<_> = [f32::from_bits(0xff80_0042), -9999.]
            .into_iter()
            .cycle()
            .take(3 * width)
            .collect();
        for value in [-9999., f32::INFINITY, f32::NEG_INFINITY, -0.] {
            let mut input = invalid.clone();
            input[2 * width - 1] = value;
            check_copy_and_p2(&input, width, 1, Some(-9999.));
            check_p3(std::slice::from_ref(&input), width, 1, Some(-9999.));
            check_p3(
                &[invalid.clone(), input, invalid.clone()],
                width,
                1,
                Some(-9999.),
            );
        }
    }
}

#[test]
fn reductions_match_scalar_across_row_boundaries_and_simd_tails() {
    for (width, offset, nodata) in cases() {
        for values in [
            &[f32::NAN, -9999.][..],
            &[0., -0., -9999., 2., f32::NAN, -5., 12.],
            &[
                f32::INFINITY,
                -3.,
                f32::NEG_INFINITY,
                0.,
                f32::from_bits(1),
                f32::from_bits(0x8000_0001),
            ],
        ] {
            let input: Vec<_> = values.iter().copied().cycle().take(2 * width).collect();
            check_copy_and_p2(&input, width, offset, nodata);
            check_p3(std::slice::from_ref(&input), width, offset, nodata);
        }
    }
}

#[test]
fn multiband_predictor3_to_planar_with_stats_matches_scalar_reference() {
    for (width, offset, nodata) in cases() {
        // Give the three AVX2 outputs distinct ranges and validity flags.
        // The last sample in band 1 is the maximum, even in a scalar tail.
        let input: Vec<Vec<f32>> = (0..5)
            .map(|b| {
                (0..2 * width)
                    .map(|i| match b {
                        0 => [
                            f32::NAN,
                            -9999.,
                            f32::INFINITY,
                            f32::NEG_INFINITY,
                            -0.,
                            f32::from_bits(1),
                            i as f32 + 1.5,
                        ][i % 7],
                        1 => f32::from_bits(0x3f01_0203 + i as u32 * 0x101),
                        2 => [f32::from_bits(0x7fc0_1234), -9999.][i % 2],
                        3 => [0., -0., f32::from_bits(1), f32::from_bits(0x8000_0001)][i % 4],
                        _ => -(i as f32) - 0.25,
                    })
                    .collect()
            })
            .collect();
        for bands in 1..=5 {
            check_p3(&input[..bands], width, offset, nodata);
        }
    }
}

#[test]
fn empty_decodes_return_empty_stats() {
    assert_eq!(
        stats::copy_f32_le_with_stats(&[], &mut [], None),
        Ok(F32Stats::EMPTY)
    );
    let mut prior = F32Stats::EMPTY;
    prior.any_nodata = true;
    for (w, h) in [(0, 0), (0, 2), (17, 0)] {
        let layout = Layout::new(w, h, 1).unwrap();
        for order in [ByteOrder::Little, ByteOrder::Big] {
            assert_eq!(
                stats::decode_f32_predictor2_with_stats(&[], layout, order, None, &mut []),
                Ok(F32Stats::EMPTY)
            );
        }
        for bands in 1..=5 {
            let mut dst: Vec<&mut [f32]> = (0..bands).map(|_| &mut [][..]).collect();
            let mut got = vec![prior; bands + 1];
            stats::decode_f32_predictor3_to_planar_with_stats(
                &mut [],
                Layout::new(w, h, bands).unwrap(),
                None,
                &mut dst,
                &mut got,
            )
            .unwrap();
            assert_eq!(got[..bands], vec![F32Stats::EMPTY; bands]);
            assert_eq!(got[bands], prior);
        }
    }
}

fn short(buffer: BufferRole, needed: usize, got: usize) -> Error {
    Error::BufferTooSmall {
        buffer,
        needed,
        got,
    }
}

#[test]
fn copy_and_predictor2_reject_short_buffers_before_writing() {
    let mut dst = [42.; 2];
    let layout = Layout::new(2, 1, 1).unwrap();
    let short_src = Err(short(BufferRole::Input, 8, 7));
    assert_eq!(
        stats::copy_f32_le_with_stats(&[0; 7], &mut dst, None),
        short_src
    );
    for order in [ByteOrder::Little, ByteOrder::Big] {
        assert_eq!(
            stats::decode_f32_predictor2_with_stats(&[0; 7], layout, order, None, &mut dst),
            short_src
        );
        assert_eq!(
            stats::decode_f32_predictor2_with_stats(&[0; 8], layout, order, None, &mut dst[..1]),
            Err(short(BufferRole::Output, 2, 1))
        );
    }
    assert_eq!(dst, [42.; 2]);
}

#[test]
fn predictor3_rejects_short_buffers_before_mutating_any_band() {
    let layout = Layout::new(3, 1, 2).unwrap();
    let mut prior = F32Stats::EMPTY;
    prior.any_nodata = true;
    for (bytes, bands, last_len, slots, error) in [
        (23, 2, 3, 2, short(BufferRole::Input, 24, 23)),
        (24, 1, 3, 2, short(BufferRole::Output, 2, 1)),
        (24, 2, 3, 1, short(BufferRole::Output, 2, 1)),
        (24, 2, 2, 2, short(BufferRole::Output, 3, 2)),
    ] {
        let mut raw = [0xa5; 24];
        let mut first = [42.; 3];
        let mut last = [43.; 3];
        let mut dst = [&mut first[..], &mut last[..last_len]];
        let mut got = [prior; 2];
        assert_eq!(
            stats::decode_f32_predictor3_to_planar_with_stats(
                &mut raw[..bytes],
                layout,
                None,
                &mut dst[..bands],
                &mut got[..slots],
            ),
            Err(error)
        );
        assert_eq!(raw, [0xa5; 24]);
        assert_eq!(first, [42.; 3]);
        assert_eq!(last, [43.; 3]);
        assert_eq!(got, [prior; 2]);
    }
}

#[test]
fn multiband_predictor3_stats_accepts_max_width_zero_height_layout() {
    // `Layout::new(width, 0, 2)` is valid up to `width = usize::MAX / (2 * 16)`.
    // The old fallback constructed a synthetic `Layout::new(row_bytes / 2, 1, 2)` whose
    // max-sample-byte check multiplied by 4x again and failed with `Error::LayoutOverflow`.
    let max_valid_width = usize::MAX / (2 * 16);
    let layout = Layout::new(max_valid_width, 0, 2).unwrap();
    let mut raw = [];
    let mut b0 = [];
    let mut b1 = [];
    let mut stats = [F32Stats::EMPTY; 2];
    stats::decode_f32_predictor3_to_planar_with_stats(
        &mut raw,
        layout,
        None,
        &mut [&mut b0, &mut b1],
        &mut stats,
    )
    .unwrap();
    assert_eq!(stats, [F32Stats::EMPTY; 2]);
}

#[test]
fn predictor2_stats_rejects_multiband_with_unsupported_samples_per_pixel() {
    for spp in 2..=5 {
        let layout = Layout::new(2, 1, spp).unwrap();
        let src = vec![0u8; 2 * spp * 4];
        let mut dst = vec![0.0f32; 2 * spp];
        let err = stats::decode_f32_predictor2_with_stats(
            &src,
            layout,
            ByteOrder::Little,
            None,
            &mut dst,
        )
        .unwrap_err();
        assert_eq!(err, Error::UnsupportedSamplesPerPixel { got: spp });
    }
}

#[test]
fn f32_stats_range_reports_min_max_only_when_valid() {
    assert_eq!(F32Stats::EMPTY.range(), None);
    let mut dst = [0.0f32; 3];
    let src: Vec<u8> = [2.0f32, f32::NAN, -1.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let st = stats::copy_f32_le_with_stats(&src, &mut dst, None).unwrap();
    assert_eq!(st.range(), Some((-1.5, 2.0)));
    let nan = f32::NAN.to_le_bytes();
    let st = stats::copy_f32_le_with_stats(&nan, &mut dst[..1], None).unwrap();
    assert!(st.any_nodata);
    assert_eq!(st.range(), None);
}
