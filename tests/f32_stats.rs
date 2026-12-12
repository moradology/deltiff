//! Compare all three fused decoders with an independent scalar reduction.
use deltiff::{ByteOrder, F32Stats, Layout, predictor3, stats};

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
