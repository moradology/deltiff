//! Compare all three fused decoders with an independent scalar reduction.
use deltiff::{ByteOrder, F32Stats, Layout, SampleWidth, predictor2, predictor3, stats};

fn check(input: &[f32], nodata: Option<f32>) {
    let width = input.len() / 2;
    let layout = Layout::new(width, 2, 1).unwrap();
    let mut expected = F32Stats::EMPTY;
    let normalized: Vec<_> = input
        .iter()
        .map(|&x| {
            if x.is_nan() || Some(x) == nodata {
                expected.any_nodata = true;
                f32::NAN
            } else {
                expected.any_valid = true;
                expected.min = expected.min.min(x);
                expected.max = expected.max.max(x);
                x
            }
        })
        .collect();
    let verify = |got: &[f32], stat: F32Stats| {
        assert_eq!(stat, expected);
        for (&x, &y) in got.iter().zip(&normalized) {
            assert!(
                x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan(),
                "{x} != {y}"
            );
        }
    };
    let mut dst = vec![42.; input.len()];
    let raw: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
    let stat = stats::copy_f32_le_with_stats(&raw, &mut dst, nodata).unwrap();
    verify(&dst, stat);

    let mut deltas = Vec::new();
    for row in input.chunks_exact(width) {
        let mut prev = 0;
        for x in row {
            deltas.extend(x.to_bits().wrapping_sub(prev).to_le_bytes());
            prev = x.to_bits();
        }
    }
    dst.fill(42.);
    let stat = stats::decode_f32_predictor2_with_stats(
        &deltas,
        layout,
        ByteOrder::Little,
        nodata,
        &mut dst,
    )
    .unwrap();
    verify(&dst, stat);

    let codec = predictor3::RowCodec::new(layout);
    let mut encoded = vec![0; raw.len()];
    for (row, bytes) in input
        .chunks_exact(width)
        .zip(encoded.chunks_exact_mut(width * 4))
    {
        codec
            .encode_row_from_planar(row, bytes, &mut vec![0; width * 4])
            .unwrap();
    }
    dst.fill(42.);
    let mut stat = [F32Stats::EMPTY];
    stats::decode_f32_predictor3_to_planar_with_stats(
        &mut encoded,
        layout,
        nodata,
        &mut [&mut dst],
        &mut stat,
    )
    .unwrap();
    verify(&dst, stat[0]);
}

#[test]
fn signed_zero_extrema_survive_simd_lanes_and_scalar_tails() {
    for width in [9, 16] {
        let layout = Layout::new(width, 1, 1).unwrap();
        for first in [0.0f32, -0.0] {
            let mut input = vec![first; width];
            input[8..].fill(-first);
            for order in [ByteOrder::Little, ByteOrder::Big] {
                let mut deltas: Vec<_> = input
                    .iter()
                    .flat_map(|x| match order {
                        ByteOrder::Little => x.to_le_bytes(),
                        ByteOrder::Big => x.to_be_bytes(),
                    })
                    .collect();
                predictor2::encode_in_place(&mut deltas, layout, SampleWidth::Four, order).unwrap();
                let mut dst = vec![0.0; width];
                let stat =
                    stats::decode_f32_predictor2_with_stats(&deltas, layout, order, None, &mut dst)
                        .unwrap();
                assert_eq!(stat.min.to_bits(), (-0.0f32).to_bits());
                assert_eq!(stat.max.to_bits(), 0.0f32.to_bits());
                assert!(
                    dst.iter()
                        .zip(&input)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
            }
        }
    }
}

#[test]
fn reductions_match_scalar_across_row_boundaries_and_simd_tails() {
    for width in [1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 65, 513] {
        for values in [
            &[f32::NAN, -9999.][..],
            &[0., -0., -9999., 2., f32::NAN, -5., 12.],
            &[f32::INFINITY, -3., f32::NEG_INFINITY, 0., f32::from_bits(1)],
        ] {
            let input: Vec<_> = values.iter().copied().cycle().take(2 * width).collect();
            for nodata in [None, Some(-9999.), Some(f32::NAN)] {
                check(&input, nodata);
            }
        }
    }
}

#[test]
fn multiband_predictor3_to_planar_with_stats_matches_scalar_reference() {
    for bands in [2usize, 3, 4, 5] {
        for width in [1usize, 3, 7, 16, 17, 33] {
            let height = 2usize;
            let pixels = width * height;
            let layout = Layout::new(width, height, bands).unwrap();
            let nodata = Some(-9999.0_f32);

            let mut expected_planar = vec![vec![0.0_f32; pixels]; bands];
            let mut expected_stats = vec![F32Stats::EMPTY; bands];
            let mut interleaved = vec![0.0_f32; pixels * bands];
            for y in 0..height {
                for x in 0..width {
                    let px = y * width + x;
                    for b in 0..bands {
                        let v = match (px + b * 3) % 7 {
                            0 => -9999.0_f32,
                            1 => f32::NAN,
                            2 => -0.0_f32,
                            3 => f32::INFINITY,
                            _ => (px as f32) * 0.5 - (b as f32) * 10.0,
                        };
                        interleaved[px * bands + b] = v;
                        if v.is_nan() || Some(v) == nodata {
                            expected_stats[b].any_nodata = true;
                            expected_planar[b][px] = f32::NAN;
                        } else {
                            expected_stats[b].any_valid = true;
                            expected_stats[b].min = expected_stats[b].min.min(v);
                            expected_stats[b].max = expected_stats[b].max.max(v);
                            expected_planar[b][px] = v;
                        }
                    }
                }
            }

            let row_bytes = width * bands * 4;
            let mut encoded: Vec<u8> = interleaved.iter().flat_map(|v| v.to_le_bytes()).collect();
            let codec = predictor3::RowCodec::new(layout);
            let mut scratch = vec![0u8; row_bytes];
            for row_out in encoded.chunks_exact_mut(row_bytes) {
                codec
                    .encode_row_chunky_in_place(
                        row_out,
                        deltiff::FloatWidth::F32,
                        ByteOrder::Little,
                        &mut scratch,
                    )
                    .unwrap();
            }

            let mut dst_bufs = vec![vec![42.0_f32; pixels]; bands];
            let mut dst_slices: Vec<&mut [f32]> =
                dst_bufs.iter_mut().map(Vec::as_mut_slice).collect();
            let mut got_stats = vec![F32Stats::EMPTY; bands];
            stats::decode_f32_predictor3_to_planar_with_stats(
                &mut encoded,
                layout,
                nodata,
                &mut dst_slices,
                &mut got_stats,
            )
            .unwrap();

            assert_eq!(got_stats, expected_stats, "bands={bands} width={width}");
            for b in 0..bands {
                for px in 0..pixels {
                    let g = dst_bufs[b][px];
                    let e = expected_planar[b][px];
                    assert!(
                        g.to_bits() == e.to_bits() || (g.is_nan() && e.is_nan()),
                        "bands={bands} width={width} b={b} px={px}: {g} != {e}"
                    );
                }
            }
        }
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
    for spp in [2usize, 3, 4] {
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
        assert_eq!(err, deltiff::Error::UnsupportedSamplesPerPixel { got: spp });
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
