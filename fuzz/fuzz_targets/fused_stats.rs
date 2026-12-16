//! Compare fused decoding with standalone decoding and a scalar per-band reduction.
#![no_main]

use arbitrary::Arbitrary;
use deltiff::{
    ByteOrder, F32Stats, FloatWidth, Layout, SampleWidth, predictor2, predictor3, stats,
};
use libfuzzer_sys::fuzz_target;

#[derive(Debug, Arbitrary)]
struct Input {
    width: u8,
    height: u8,
    bands: u8,
    nodata: u8,
    big_endian: bool,
    offset: u8,
    mode: u8,
    edge: u8,
    position: u16,
    bits: Vec<u32>,
}

fn verify_roundtrip(original: &[f32], decoded: &[f32]) {
    assert_eq!(original.len(), decoded.len());
    for (&v, &actual) in original.iter().zip(decoded) {
        if v.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(v.to_bits(), actual.to_bits());
        }
    }
}

fn verify(values: &[f32], decoded: &[f32], nodata: Option<f32>, got: F32Stats) {
    assert_eq!(values.len(), decoded.len());
    let mut expected = F32Stats::EMPTY;
    for (&v, &actual) in values.iter().zip(decoded) {
        if v.is_nan() || Some(v) == nodata {
            assert!(actual.is_nan());
            expected.any_nodata = true;
        } else {
            assert_eq!(actual.to_bits(), v.to_bits());
            expected.any_valid = true;
            // With NaNs excluded, total order also selects -0 for min and +0 for max.
            if v.total_cmp(&expected.min).is_lt() {
                expected.min = v;
            }
            if v.total_cmp(&expected.max).is_gt() {
                expected.max = v;
            }
        }
    }
    assert_eq!(got, expected);
    assert_eq!(got.min.to_bits(), expected.min.to_bits());
    assert_eq!(got.max.to_bits(), expected.max.to_bits());
}

fuzz_target!(|input: Input| {
    let w = usize::from(input.width % 68);
    let h = usize::from(input.height % 5);
    let bands = 1 + usize::from(input.bands % 6);
    let pixels = w * h;
    let off = usize::from(input.offset % 32);
    let nodata = match input.nodata % 5 {
        0 => None,
        1 => Some(-9999.0),
        2 => Some(f32::NAN),
        3 => Some(-0.0),
        _ => Some(f32::INFINITY),
    };
    let order = if input.big_endian {
        ByteOrder::Big
    } else {
        ByteOrder::Little
    };
    // Inject at most one edge per band so wide tiles can retain finite extrema.
    let edges = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        f32::from_bits(1),
        -9999.0,
        1.0,
        -2.0,
    ];
    let mut bits = input.bits.into_iter().cycle();
    let position = usize::from(input.position) % pixels.max(1);
    let edge = edges[usize::from(input.edge) % edges.len()];
    let mut values = Vec::with_capacity(pixels * bands);
    for _ in 0..bands {
        for i in 0..pixels {
            let v = f32::from_bits(bits.next().unwrap_or(i as u32));
            let finite = if v.is_finite() { v } else { 1.0 };
            values.push(match input.mode % 5 {
                0 => v,
                1 => finite,
                2 => nodata.unwrap_or(f32::NAN),
                3 => 0.0_f32.copysign(v),
                _ if i == position => edge,
                _ => finite,
            });
        }
    }

    // Copy and Predictor 2 operate on one band at a time.
    let single = Layout::new(w, h, 1).unwrap();
    let mut dst = vec![42.; pixels];
    for b in 0..bands {
        let band = &values[b * pixels..(b + 1) * pixels];
        let mut raw = vec![0xa5; off];
        raw.extend(band.iter().flat_map(|v| v.to_le_bytes()));
        let src = &mut raw[off..];
        dst.fill(42.);
        let got = stats::copy_f32_le_with_stats(src, &mut dst, nodata).unwrap();
        verify(band, &dst, nodata, got);

        if input.big_endian {
            for word in src.chunks_exact_mut(4) {
                word.reverse();
            }
        }
        predictor2::encode_in_place(src, single, SampleWidth::Four, order).unwrap();
        dst.fill(42.);
        let got =
            stats::decode_f32_predictor2_with_stats(src, single, order, nodata, &mut dst).unwrap();
        predictor2::decode_in_place(src, single, SampleWidth::Four, order).unwrap();
        let reference: Vec<_> = src
            .chunks_exact(4)
            .map(|word| {
                let bytes = word.try_into().unwrap();
                match order {
                    ByteOrder::Little => f32::from_le_bytes(bytes),
                    ByteOrder::Big => f32::from_be_bytes(bytes),
                }
            })
            .collect();
        verify_roundtrip(band, &reference);
        verify(&reference, &dst, nodata, got);
    }

    let layout = Layout::new(w, h, bands).unwrap();
    let mut scratch = vec![0xa5; predictor3::scratch_len(layout, FloatWidth::F32)];
    let mut raw = vec![0xa5; off + values.len() * 4];
    let src = &mut raw[off..];
    predictor3::encode_from_planar(&values, layout, src, &mut scratch).unwrap();
    let mut reference = vec![0f32; values.len()];
    predictor3::decode_to_planar(src, layout, &mut reference, &mut scratch).unwrap();
    verify_roundtrip(&values, &reference);
    let mut decoded = vec![vec![42.; pixels]; bands];
    let mut slices: Vec<_> = decoded.iter_mut().map(Vec::as_mut_slice).collect();
    let mut results = vec![F32Stats::EMPTY; bands];
    stats::decode_f32_predictor3_to_planar_with_stats(
        src,
        layout,
        nodata,
        &mut slices,
        &mut results,
    )
    .unwrap();
    for b in 0..bands {
        verify(
            &reference[b * pixels..(b + 1) * pixels],
            &decoded[b],
            nodata,
            results[b],
        );
    }
});
