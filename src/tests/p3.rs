use super::bytes;
use crate::predictor3::*;
use crate::{Error, TileLayout, f16_to_f32, f32_to_f16_bits};

/// Independent reference encoder for one band-planar typed buffer of LE sample bytes.
fn ref_encode<const B: usize>(samples: &[[u8; B]], l: TileLayout) -> Vec<u8> {
    let (w, h, spp) = (l.width, l.height, l.samples_per_pixel);
    let pixels = w * h;
    let spr = w * spp;
    let mut out = vec![0u8; spr * B * h];
    for y in 0..h {
        // Planes: plane k holds byte (B-1-k) of each chunky sample, then diff with stride spp.
        let mut planes = vec![0u8; spr * B];
        for x in 0..w {
            for b in 0..spp {
                let s = samples[b * pixels + y * w + x];
                for k in 0..B {
                    planes[k * spr + x * spp + b] = s[B - 1 - k];
                }
            }
        }
        for i in 0..planes.len() {
            out[y * spr * B + i] = if i < spp {
                planes[i]
            } else {
                planes[i].wrapping_sub(planes[i - spp])
            };
        }
    }
    out
}

fn specials_f32() -> Vec<f32> {
    vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1), // subnormal
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7F80_0001), // signaling NaN payload
        f32::from_bits(0xFFC1_2345),
        -9999.0,
        std::f32::consts::PI,
    ]
}

fn f32_tile(n: usize, seed: u64) -> Vec<f32> {
    let sp = specials_f32();
    let raw = bytes(n * 4, seed);
    raw.chunks_exact(4)
        .enumerate()
        .map(|(i, c)| {
            if i % 5 == 0 {
                sp[(i / 5) % sp.len()]
            } else {
                // Smooth-ish data, like real rasters.
                (i as f32 * 0.37).sin() * 100.0 + f32::from(c[0]) * 1e-3
            }
        })
        .collect()
}

fn bits32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn known_answer_f32_matches_tiff_tech_note_3() {
    // 1.0 = 0x3F800000, 2.0 = 0x40000000. MSB-first planes: [3F 40][80 00][00 00][00 00]
    // form one row of 8 bytes, which is then differenced bytewise across the whole row:
    // 3F, 40-3F, 80-40, 00-80, 0, 0, 0, 0.
    let l = TileLayout::new(2, 1, 1);
    let mut out = [0u8; 8];
    encode_f32(&[1.0, 2.0], l, &mut out).unwrap();
    assert_eq!(out, [0x3F, 0x01, 0x40, 0x80, 0, 0, 0, 0]);
    let mut back = [0f32; 2];
    decode_f32(&out, l, &mut back).unwrap();
    assert_eq!(back, [1.0, 2.0]);
}

#[test]
fn known_answer_f64_and_f16() {
    // f64 1.0 = 0x3FF0_0000_0000_0000, 3.0 = 0x4008_0000_0000_0000: row
    // [3F 40 F0 08 00 ...] -> [3F, 01, B0, 18, F8, 0 ...].
    let l = TileLayout::new(2, 1, 1);
    let mut out = [0u8; 16];
    encode_f64(&[1.0, 3.0], l, &mut out).unwrap();
    assert_eq!(
        out,
        [
            0x3F, 0x01, 0xB0, 0x18, 0xF8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ]
    );
    // f16 1.0 = 0x3C00, 2.0 = 0x4000: row [3C 40 00 00] -> [3C, 04, C0, 00].
    let mut out = [0u8; 4];
    encode_f16_bits(&[0x3C00, 0x4000], l, &mut out).unwrap();
    assert_eq!(out, [0x3C, 0x04, 0xC0, 0x00]);
    let mut v = [0f32; 2];
    decode_f16(&out, l, &mut v).unwrap();
    assert_eq!(v, [1.0, 2.0]);
}

#[test]
fn f32_encode_matches_reference_and_decode_roundtrips_bit_exact() {
    for spp in [1usize, 2, 3, 4, 5] {
        for (w, h) in [
            (1, 1),
            (2, 2),
            (7, 3),
            (15, 2),
            (16, 2),
            (17, 3),
            (31, 2),
            (33, 2),
            (64, 2),
            (65, 3),
            (130, 2),
        ] {
            let l = TileLayout::new(w, h, spp);
            let src = f32_tile(w * h * spp, (w * 31 + spp) as u64);
            let mut enc = vec![0u8; w * h * spp * 4];
            encode_f32(&src, l, &mut enc).unwrap();
            let le: Vec<[u8; 4]> = src.iter().map(|v| v.to_le_bytes()).collect();
            assert_eq!(enc, ref_encode(&le, l), "encode spp={spp} {w}x{h}");

            let mut dec = vec![0f32; src.len()];
            decode_f32(&enc, l, &mut dec).unwrap();
            assert_eq!(bits32(&dec), bits32(&src), "decode spp={spp} {w}x{h}");

            let mut scratch = enc.clone();
            let mut dec2 = vec![0f32; src.len()];
            decode_f32_in_place(&mut scratch, l, &mut dec2).unwrap();
            assert_eq!(bits32(&dec2), bits32(&src), "in-place spp={spp} {w}x{h}");
        }
    }
}

#[test]
fn f64_and_f16_roundtrip_bit_exact_across_shapes() {
    for spp in [1usize, 2, 3, 5] {
        for (w, h) in [(1, 1), (3, 2), (17, 2), (65, 2)] {
            let l = TileLayout::new(w, h, spp);
            let n = w * h * spp;

            let src64: Vec<f64> = bytes(n * 8, (n + spp) as u64)
                .chunks_exact(8)
                .map(|c| f64::from_bits(u64::from_le_bytes(c.try_into().unwrap())))
                .collect();
            let mut enc = vec![0u8; n * 8];
            encode_f64(&src64, l, &mut enc).unwrap();
            let le: Vec<[u8; 8]> = src64.iter().map(|v| v.to_le_bytes()).collect();
            assert_eq!(enc, ref_encode(&le, l), "f64 encode spp={spp} {w}x{h}");
            let mut dec = vec![0f64; n];
            decode_f64(&enc, l, &mut dec).unwrap();
            assert_eq!(
                dec.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                src64.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let mut dec_ip = vec![0f64; n];
            decode_f64_in_place(&mut enc, l, &mut dec_ip).unwrap();
            assert_eq!(
                dec_ip.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                src64.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let src16: Vec<u16> = bytes(n * 2, n as u64 + 9)
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let mut enc = vec![0u8; n * 2];
            encode_f16_bits(&src16, l, &mut enc).unwrap();
            let le: Vec<[u8; 2]> = src16.iter().map(|v| v.to_le_bytes()).collect();
            assert_eq!(enc, ref_encode(&le, l), "f16 encode spp={spp} {w}x{h}");
            let mut dec = vec![0u16; n];
            decode_f16_bits(&enc, l, &mut dec).unwrap();
            assert_eq!(dec, src16);
            let mut dec_ip = vec![0u16; n];
            decode_f16_bits_in_place(&mut enc.clone(), l, &mut dec_ip).unwrap();
            assert_eq!(dec_ip, src16);
            let mut wide = vec![0f32; n];
            decode_f16(&enc, l, &mut wide).unwrap();
            let mut wide_ip = vec![0f32; n];
            decode_f16_in_place(&mut enc, l, &mut wide_ip).unwrap();
            for ((a, b), bits) in wide.iter().zip(&wide_ip).zip(&src16) {
                assert_eq!(a.to_bits(), f16_to_f32(*bits).to_bits());
                assert_eq!(b.to_bits(), a.to_bits());
            }
        }
    }
}

#[test]
fn encode_f16_from_f32_quantizes_like_helper() {
    let l = TileLayout::new(9, 2, 1);
    let src: Vec<f32> = (0..18).map(|i| i as f32 * 123.456 - 500.0).collect();
    let mut a = vec![0u8; 36];
    let mut b = vec![0u8; 36];
    encode_f16(&src, l, &mut a).unwrap();
    let bits: Vec<u16> = src.iter().map(|&v| f32_to_f16_bits(v)).collect();
    encode_f16_bits(&bits, l, &mut b).unwrap();
    assert_eq!(a, b);
}

#[test]
fn in_place_encode_matches_typed_encode_for_every_width() {
    for spp in [1usize, 3, 4] {
        let l = TileLayout::new(37, 3, spp);
        let n = 37 * 3 * spp;
        let src = f32_tile(n, 5);
        let mut typed = vec![0u8; n * 4];
        encode_f32(&src, l, &mut typed).unwrap();
        // Chunky LE bytes for the in-place variant.
        let mut chunky = vec![0u8; n * 4];
        for y in 0..3 {
            for x in 0..37 {
                for b in 0..spp {
                    let off = ((y * 37 + x) * spp + b) * 4;
                    chunky[off..off + 4]
                        .copy_from_slice(&src[b * 37 * 3 + y * 37 + x].to_le_bytes());
                }
            }
        }
        encode_in_place(&mut chunky, l, 4).unwrap();
        assert_eq!(chunky, typed, "spp={spp}");
    }
}

#[test]
fn huge_rows_beyond_typical_stack_buffers_roundtrip() {
    for spp in [1usize, 3] {
        let l = TileLayout::new(6000, 2, spp);
        let n = 6000 * 2 * spp;
        let src = f32_tile(n, 77);
        let mut enc = vec![0u8; n * 4];
        encode_f32(&src, l, &mut enc).unwrap();
        let mut dec = vec![0f32; n];
        decode_f32(&enc, l, &mut dec).unwrap();
        assert_eq!(bits32(&dec), bits32(&src));

        let src64: Vec<f64> = src.iter().map(|&v| f64::from(v)).collect();
        let mut enc = vec![0u8; n * 8];
        encode_f64(&src64, l, &mut enc).unwrap();
        let mut dec = vec![0f64; n];
        decode_f64(&enc, l, &mut dec).unwrap();
        assert_eq!(
            dec.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            src64.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn decode_leaves_source_intact_and_in_place_requires_only_dst_capacity() {
    let l = TileLayout::new(20, 2, 3);
    let src = f32_tile(120, 1);
    let mut enc = vec![0u8; 480];
    encode_f32(&src, l, &mut enc).unwrap();
    let keep = enc.clone();
    let mut dec = vec![0f32; 130]; // oversized dst is fine
    decode_f32(&enc, l, &mut dec).unwrap();
    assert_eq!(enc, keep);
    assert_eq!(bits32(&dec[..120]), bits32(&src));
    assert!(dec[120..].iter().all(|&v| v == 0.0));
}

#[test]
fn zero_dimensions_and_errors() {
    let mut out: [u8; 0] = [];
    for l in [TileLayout::new(0, 3, 1), TileLayout::new(3, 0, 2)] {
        encode_f32(&[], l, &mut out).unwrap();
        decode_f32(&[], l, &mut []).unwrap();
        encode_in_place(&mut out, l, 8).unwrap();
        decode_f64_in_place(&mut [], l, &mut []).unwrap();
    }

    let l = TileLayout::new(4, 2, 1);
    let mut buf = [0u8; 8];
    for w in [0usize, 1, 3, 5, 16] {
        assert_eq!(
            encode_in_place(&mut buf, l, w),
            Err(Error::UnsupportedSampleWidth(w))
        );
    }
    assert_eq!(
        encode_f32(&[0.0; 8], TileLayout::new(4, 2, 0), &mut [0; 32]),
        Err(Error::InvalidSamplesPerPixel)
    );
    // dst bytes too short
    assert_eq!(
        encode_f32(&[0.0; 8], l, &mut [0; 31]),
        Err(Error::SizeMismatch {
            expected: 32,
            got: 31
        })
    );
    // src samples too short
    assert_eq!(
        encode_f32(&[0.0; 7], l, &mut [0; 32]),
        Err(Error::SizeMismatch {
            expected: 8,
            got: 7
        })
    );
    // decode: short source / short destination
    assert_eq!(
        decode_f32(&[0; 31], l, &mut [0.0; 8]),
        Err(Error::SizeMismatch {
            expected: 32,
            got: 31
        })
    );
    assert_eq!(
        decode_f32(&[0; 32], l, &mut [0.0; 7]),
        Err(Error::SizeMismatch {
            expected: 8,
            got: 7
        })
    );
    assert_eq!(
        decode_f64(&[0; 32], l, &mut [0.0; 8]),
        Err(Error::SizeMismatch {
            expected: 64,
            got: 32
        })
    );
    assert!(decode_f16(&[0; 15], l, &mut [0.0; 8]).is_err());
    // overflow
    let huge = TileLayout::new(usize::MAX / 2, 4, 3);
    assert!(decode_f32(&[], huge, &mut []).is_err());
    assert!(encode_f64(&[], huge, &mut []).is_err());
    assert!(encode_in_place(&mut [], huge, 4).is_err());
}

#[test]
fn hostile_truncated_buffers_never_panic() {
    for spp in [1usize, 2, 3, 4] {
        for w in [1usize, 15, 16, 17, 33] {
            let l = TileLayout::new(w, 2, spp);
            let n = w * 2 * spp;
            for len in [0, 1, n * 4 / 2, n * 4 - 1] {
                let src = vec![0u8; len];
                assert!(decode_f32(&src, l, &mut vec![0.0; n]).is_err());
                assert!(decode_f32_in_place(&mut src.clone(), l, &mut vec![0.0; n]).is_err());
                assert!(encode_in_place(&mut src.clone(), l, 4).is_err());
                assert!(encode_f32(&vec![0.0; n], l, &mut src.clone()).is_err());
            }
        }
    }
}
