use super::{bytes, offsets, thin};
use crate::predictor3::*;
use crate::{
    BufferRole, ByteOrder, Error, FloatWidth, Layout, Result, f16_to_f32, f32_to_f16_bits,
};

fn lay(w: usize, h: usize, spp: usize) -> Layout {
    Layout::new(w, h, spp).unwrap()
}

fn scratch_for<T: FloatSample>(l: Layout) -> Vec<u8> {
    vec![0u8; Predictor3::new(l).scratch_len(T::WIDTH)]
}

/// [`decode_to_planar`] with exactly-sized fresh scratch.
fn dec<T: FloatSample>(src: &[u8], l: Layout, dst: &mut [T]) -> Result<()> {
    Predictor3::new(l).decode_to_planar(src, dst, &mut scratch_for::<T>(l))
}

/// [`encode_from_planar`] with exactly-sized fresh scratch.
fn enc<T: FloatSample>(src: &[T], l: Layout, dst: &mut [u8]) -> Result<()> {
    Predictor3::new(l).encode_from_planar(src, dst, &mut scratch_for::<T>(l))
}

/// [`encode_chunky_in_place`] with exactly-sized fresh scratch.
fn enc_chunky(buf: &mut [u8], l: Layout, w: FloatWidth, order: ByteOrder) -> Result<()> {
    Predictor3::new(l).encode_chunky_in_place(
        buf,
        w,
        order,
        &mut vec![0u8; Predictor3::new(l).scratch_len(w)],
    )
}

/// [`decode_chunky_in_place`] with exactly-sized fresh scratch.
fn dec_chunky(buf: &mut [u8], l: Layout, w: FloatWidth, order: ByteOrder) -> Result<()> {
    Predictor3::new(l).decode_chunky_in_place(
        buf,
        w,
        order,
        &mut vec![0u8; Predictor3::new(l).scratch_len(w)],
    )
}

fn swap_elements(buf: &[u8], elem_bytes: usize) -> Vec<u8> {
    buf.chunks_exact(elem_bytes)
        .flat_map(|c| c.iter().rev().copied())
        .collect()
}

fn bits64(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Band-planar samples -> chunky little-endian bytes (the `encode_chunky_in_place` layout).
fn chunky<T: Copy, const B: usize>(src: &[T], l: Layout, le: impl Fn(T) -> [u8; B]) -> Vec<u8> {
    let (w, h, spp) = (l.width(), l.height(), l.samples_per_pixel());
    let mut out = vec![0u8; w * h * spp * B];
    for y in 0..h {
        for x in 0..w {
            for s in 0..spp {
                let o = ((y * w + x) * spp + s) * B;
                out[o..o + B].copy_from_slice(&le(src[s * w * h + y * w + x]));
            }
        }
    }
    out
}

/// Independent reference encoder for one band-planar typed buffer of LE sample bytes.
fn ref_encode<const B: usize>(samples: &[[u8; B]], l: Layout) -> Vec<u8> {
    let (w, h, spp) = (l.width(), l.height(), l.samples_per_pixel());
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
    let l = lay(2, 1, 1);
    let mut out = [0u8; 8];
    enc(&[1.0f32, 2.0], l, &mut out).unwrap();
    assert_eq!(out, [0x3F, 0x01, 0x40, 0x80, 0, 0, 0, 0]);
    let mut back = [0f32; 2];
    dec(&out, l, &mut back).unwrap();
    assert_eq!(back, [1.0, 2.0]);
}

#[test]
fn known_answer_f64_and_f16() {
    // f64 1.0 = 0x3FF0_0000_0000_0000, 3.0 = 0x4008_0000_0000_0000: row
    // [3F 40 F0 08 00 ...] -> [3F, 01, B0, 18, F8, 0 ...].
    let l = lay(2, 1, 1);
    let mut out = [0u8; 16];
    enc(&[1.0f64, 3.0], l, &mut out).unwrap();
    assert_eq!(
        out,
        [
            0x3F, 0x01, 0xB0, 0x18, 0xF8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ]
    );
    // f16 1.0 = 0x3C00, 2.0 = 0x4000: row [3C 40 00 00] -> [3C, 04, C0, 00].
    let mut out = [0u8; 4];
    enc(&[0x3C00u16, 0x4000], l, &mut out).unwrap();
    assert_eq!(out, [0x3C, 0x04, 0xC0, 0x00]);
    let mut v = [0u16; 2];
    dec(&out, l, &mut v).unwrap();
    assert_eq!(v.map(f16_to_f32), [1.0, 2.0]);
}

#[test]
#[cfg_attr(miri, ignore = "exhaustive sweep; too slow under Miri")]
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
            let l = lay(w, h, spp);
            let src = f32_tile(w * h * spp, (w * 31 + spp) as u64);
            let mut encoded = vec![0u8; w * h * spp * 4];
            enc(&src, l, &mut encoded).unwrap();
            let le: Vec<[u8; 4]> = src.iter().map(|v| v.to_le_bytes()).collect();
            assert_eq!(encoded, ref_encode(&le, l), "encode spp={spp} {w}x{h}");

            let mut decoded = vec![0f32; src.len()];
            dec(&encoded, l, &mut decoded).unwrap();
            assert_eq!(bits32(&decoded), bits32(&src), "decode spp={spp} {w}x{h}");

            let mut work = encoded.clone();
            let mut dec2 = vec![0f32; src.len()];
            Predictor3::new(l)
                .decode_to_planar_in_place(&mut work, &mut dec2)
                .unwrap();
            assert_eq!(bits32(&dec2), bits32(&src), "in-place spp={spp} {w}x{h}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "exhaustive sweep; too slow under Miri")]
fn f64_and_f16_roundtrip_bit_exact_across_shapes() {
    for spp in [1usize, 2, 3, 5] {
        for (w, h) in [(1, 1), (3, 2), (17, 2), (65, 2)] {
            let l = lay(w, h, spp);
            let n = w * h * spp;

            let src64: Vec<f64> = bytes(n * 8, (n + spp) as u64)
                .chunks_exact(8)
                .map(|c| f64::from_bits(u64::from_le_bytes(c.try_into().unwrap())))
                .collect();
            let mut encoded = vec![0u8; n * 8];
            enc(&src64, l, &mut encoded).unwrap();
            let le: Vec<[u8; 8]> = src64.iter().map(|v| v.to_le_bytes()).collect();
            assert_eq!(encoded, ref_encode(&le, l), "f64 encode spp={spp} {w}x{h}");
            let mut decoded = vec![0f64; n];
            dec(&encoded, l, &mut decoded).unwrap();
            assert_eq!(bits64(&decoded), bits64(&src64));
            let mut dec_ip = vec![0f64; n];
            Predictor3::new(l)
                .decode_to_planar_in_place(&mut encoded, &mut dec_ip)
                .unwrap();
            assert_eq!(bits64(&dec_ip), bits64(&src64));

            let src16: Vec<u16> = bytes(n * 2, n as u64 + 9)
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let mut encoded = vec![0u8; n * 2];
            enc(&src16, l, &mut encoded).unwrap();
            let le: Vec<[u8; 2]> = src16.iter().map(|v| v.to_le_bytes()).collect();
            assert_eq!(encoded, ref_encode(&le, l), "f16 encode spp={spp} {w}x{h}");
            let mut decoded = vec![0u16; n];
            dec(&encoded, l, &mut decoded).unwrap();
            assert_eq!(decoded, src16);
            let mut dec_ip = vec![0u16; n];
            Predictor3::new(l)
                .decode_to_planar_in_place(&mut encoded, &mut dec_ip)
                .unwrap();
            assert_eq!(dec_ip, src16);
        }
    }
}

#[test]
fn chunky_in_place_encode_and_decode_match_planar_for_every_width_and_byte_order() {
    for spp in [1usize, 2, 3, 4, 5] {
        let l = lay(37, 3, spp);
        let n = 37 * 3 * spp;
        let src = f32_tile(n, 5);

        for order in [ByteOrder::Little, ByteOrder::Big] {
            // f32
            let mut planar = vec![0u8; n * 4];
            enc(&src, l, &mut planar).unwrap();
            let orig_le = chunky(&src, l, f32::to_le_bytes);
            let orig = match order {
                ByteOrder::Little => orig_le,
                ByteOrder::Big => swap_elements(&orig_le, 4),
            };
            let mut buf = orig.clone();
            enc_chunky(&mut buf, l, FloatWidth::F32, order).unwrap();
            assert_eq!(buf, planar, "f32 encode spp={spp} {order:?}");
            dec_chunky(&mut buf, l, FloatWidth::F32, order).unwrap();
            assert_eq!(buf, orig, "f32 decode spp={spp} {order:?}");

            // f64
            let src64: Vec<f64> = src.iter().map(|&v| f64::from(v) * 3.0).collect();
            let mut planar = vec![0u8; n * 8];
            enc(&src64, l, &mut planar).unwrap();
            let orig_le = chunky(&src64, l, f64::to_le_bytes);
            let orig = match order {
                ByteOrder::Little => orig_le,
                ByteOrder::Big => swap_elements(&orig_le, 8),
            };
            let mut buf = orig.clone();
            enc_chunky(&mut buf, l, FloatWidth::F64, order).unwrap();
            assert_eq!(buf, planar, "f64 encode spp={spp} {order:?}");
            dec_chunky(&mut buf, l, FloatWidth::F64, order).unwrap();
            assert_eq!(buf, orig, "f64 decode spp={spp} {order:?}");

            // f16
            let src16: Vec<u16> = src.iter().map(|&v| f32_to_f16_bits(v)).collect();
            let mut planar = vec![0u8; n * 2];
            enc(&src16, l, &mut planar).unwrap();
            let orig_le = chunky(&src16, l, u16::to_le_bytes);
            let orig = match order {
                ByteOrder::Little => orig_le,
                ByteOrder::Big => swap_elements(&orig_le, 2),
            };
            let mut buf = orig.clone();
            enc_chunky(&mut buf, l, FloatWidth::F16, order).unwrap();
            assert_eq!(buf, planar, "f16 encode spp={spp} {order:?}");
            dec_chunky(&mut buf, l, FloatWidth::F16, order).unwrap();
            assert_eq!(buf, orig, "f16 decode spp={spp} {order:?}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "exhaustive sweep; too slow under Miri")]
fn huge_rows_beyond_typical_stack_buffers_roundtrip() {
    for spp in [1usize, 3] {
        let l = lay(6000, 2, spp);
        let n = 6000 * 2 * spp;
        let src = f32_tile(n, 77);
        let mut encoded = vec![0u8; n * 4];
        enc(&src, l, &mut encoded).unwrap();
        let mut decoded = vec![0f32; n];
        dec(&encoded, l, &mut decoded).unwrap();
        assert_eq!(bits32(&decoded), bits32(&src));

        let src64: Vec<f64> = src.iter().map(|&v| f64::from(v)).collect();
        let mut encoded = vec![0u8; n * 8];
        enc(&src64, l, &mut encoded).unwrap();
        let mut decoded = vec![0f64; n];
        dec(&encoded, l, &mut decoded).unwrap();
        assert_eq!(bits64(&decoded), bits64(&src64));
    }
}

#[test]
fn decode_leaves_source_intact_and_oversized_dst_tail_untouched() {
    let l = lay(20, 2, 3);
    let src = f32_tile(120, 1);
    let mut encoded = vec![0u8; 480];
    enc(&src, l, &mut encoded).unwrap();
    let keep = encoded.clone();
    let mut decoded = vec![0f32; 130]; // oversized dst is fine
    dec(&encoded, l, &mut decoded).unwrap();
    assert_eq!(encoded, keep);
    assert_eq!(bits32(&decoded[..120]), bits32(&src));
    assert!(decoded[120..].iter().all(|&v| v == 0.0));
}

#[test]
fn zero_area_layouts_are_noops() {
    for l in [lay(0, 3, 1), lay(3, 0, 2), lay(0, usize::MAX, 1)] {
        let mut scratch = vec![0u8; Predictor3::new(l).scratch_len(FloatWidth::F64)];
        let mut empty: [u8; 0] = [];
        enc::<f32>(&[], l, &mut empty).unwrap();
        dec::<f32>(&[], l, &mut []).unwrap();
        Predictor3::new(l)
            .encode_chunky_in_place(&mut empty, FloatWidth::F64, ByteOrder::Little, &mut scratch)
            .unwrap();
        Predictor3::new(l)
            .decode_chunky_in_place(&mut empty, FloatWidth::F64, ByteOrder::Big, &mut scratch)
            .unwrap();
        Predictor3::new(l)
            .decode_to_planar_in_place::<f64>(&mut [], &mut [])
            .unwrap();
        Predictor3::new(l)
            .decode_to_planar_in_place::<u16>(&mut [], &mut [])
            .unwrap();
    }
}

#[test]
fn short_buffers_are_reported_with_role_needed_and_got() {
    let l = lay(4, 2, 1);
    let too_small = |buffer, needed, got| {
        Err(Error::BufferTooSmall {
            buffer,
            needed,
            got,
        })
    };
    // dst bytes too short
    assert_eq!(
        enc(&[0f32; 8], l, &mut [0; 31]),
        too_small(BufferRole::Output, 32, 31)
    );
    // src samples too short
    assert_eq!(
        enc(&[0f32; 7], l, &mut [0; 32]),
        too_small(BufferRole::Input, 8, 7)
    );
    // decode: short source / short destination
    assert_eq!(
        dec(&[0; 31], l, &mut [0f32; 8]),
        too_small(BufferRole::Input, 32, 31)
    );
    assert_eq!(
        dec(&[0; 32], l, &mut [0f32; 7]),
        too_small(BufferRole::Output, 8, 7)
    );
    assert_eq!(
        dec(&[0; 32], l, &mut [0f64; 8]),
        too_small(BufferRole::Input, 64, 32)
    );
    assert_eq!(
        dec(&[0; 15], l, &mut [0u16; 8]),
        too_small(BufferRole::Input, 16, 15)
    );
    assert_eq!(
        Predictor3::new(l).decode_to_planar_in_place(&mut [0; 63], &mut [0f64; 8]),
        too_small(BufferRole::Input, 64, 63)
    );
    assert_eq!(
        enc_chunky(&mut [0; 15], l, FloatWidth::F16, ByteOrder::Little),
        too_small(BufferRole::InPlace, 16, 15)
    );
    assert_eq!(
        dec_chunky(&mut [0; 15], l, FloatWidth::F16, ByteOrder::Big),
        too_small(BufferRole::InPlace, 16, 15)
    );
}

#[test]
fn hostile_truncated_buffers_never_panic() {
    for spp in [1usize, 2, 3, 4] {
        for w in [1usize, 15, 16, 17, 33] {
            let l = lay(w, 2, spp);
            let n = w * 2 * spp;
            for len in [0, 1, n * 4 / 2, n * 4 - 1] {
                let src = vec![0u8; len];
                assert!(dec(&src, l, &mut vec![0f32; n]).is_err());
                assert!(
                    Predictor3::new(l)
                        .decode_to_planar_in_place(&mut src.clone(), &mut vec![0f32; n])
                        .is_err()
                );
                assert!(
                    enc_chunky(&mut src.clone(), l, FloatWidth::F32, ByteOrder::Little).is_err()
                );
                assert!(dec_chunky(&mut src.clone(), l, FloatWidth::F32, ByteOrder::Big).is_err());
                assert!(enc(&vec![0f32; n], l, &mut src.clone()).is_err());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Issue #1: caller-supplied scratch, misaligned subslices, vector tails.
// ---------------------------------------------------------------------------

const SHAPES: &[(usize, usize)] = &[
    (1, 1),
    (7, 2),
    (8, 2),
    (9, 1),
    (15, 2),
    (16, 2),
    (17, 3),
    (31, 1),
    (32, 2),
    (33, 2),
    (47, 1),
    (48, 2),
    (49, 2),
];

#[test]
fn scratch_len_is_one_scanline_for_every_layout() {
    assert_eq!(
        Predictor3::new(lay(7, 99, 3)).scratch_len(FloatWidth::F32),
        7 * 3 * 4
    );
    assert_eq!(
        Predictor3::new(lay(0, 5, 3)).scratch_len(FloatWidth::F64),
        0
    );
    // Zero height still needs a scanline: the buffer requirement does not depend on height.
    assert_eq!(
        Predictor3::new(lay(5, 0, 3)).scratch_len(FloatWidth::F16),
        5 * 3 * 2
    );
    for w in [
        FloatWidth::F16,
        FloatWidth::F32,
        FloatWidth::F64,
        FloatWidth::CF64,
    ] {
        assert_eq!(Predictor3::new(lay(4, 4, 1)).scratch_len(w), 4 * w.bytes());
        assert_eq!(
            Predictor3::new(lay(4, 4, 1)).scratch_len(w),
            lay(4, 4, 1).float_row_bytes(w)
        );
    }
}

#[test]
fn zero_height_still_validates_scratch() {
    let l = lay(5, 0, 1);
    let need = Err(Error::BufferTooSmall {
        buffer: BufferRole::Scratch,
        needed: 20,
        got: 0,
    });
    assert_eq!(
        Predictor3::new(l).decode_to_planar::<f32>(&[], &mut [], &mut []),
        need
    );
    assert_eq!(
        Predictor3::new(l).encode_from_planar::<f32>(&[], &mut [], &mut []),
        need
    );
    assert_eq!(
        Predictor3::new(l).encode_chunky_in_place(
            &mut [],
            FloatWidth::F32,
            ByteOrder::Little,
            &mut []
        ),
        need
    );
    assert_eq!(
        Predictor3::new(l).decode_chunky_in_place(
            &mut [],
            FloatWidth::F32,
            ByteOrder::Big,
            &mut []
        ),
        need
    );
    let mut scratch = [0u8; 20];
    Predictor3::new(l)
        .decode_to_planar::<f32>(&[], &mut [], &mut scratch)
        .unwrap();
    Predictor3::new(l)
        .encode_from_planar::<f32>(&[], &mut [], &mut scratch)
        .unwrap();
    Predictor3::new(l)
        .encode_chunky_in_place(&mut [], FloatWidth::F32, ByteOrder::Little, &mut scratch)
        .unwrap();
    Predictor3::new(l)
        .decode_chunky_in_place(&mut [], FloatWidth::F32, ByteOrder::Big, &mut scratch)
        .unwrap();
    // Zero width needs no scratch at all.
    let l = lay(0, 4, 3);
    Predictor3::new(l)
        .decode_to_planar::<f32>(&[], &mut [], &mut [])
        .unwrap();
    Predictor3::new(l)
        .encode_chunky_in_place(&mut [], FloatWidth::F64, ByteOrder::Little, &mut [])
        .unwrap();
    Predictor3::new(l)
        .decode_chunky_in_place(&mut [], FloatWidth::F64, ByteOrder::Big, &mut [])
        .unwrap();
}

#[test]
fn undersized_scratch_is_rejected_for_every_scratch_entry_point() {
    let l = lay(4, 2, 1);
    let mut small = [0u8; 15];
    let err = Err(Error::BufferTooSmall {
        buffer: BufferRole::Scratch,
        needed: 16,
        got: 15,
    });
    let mut f = [0f32; 8];
    assert_eq!(
        Predictor3::new(l).decode_to_planar(&[0; 32], &mut f, &mut small),
        err
    );
    assert_eq!(
        Predictor3::new(l).encode_from_planar(&f, &mut [0; 32], &mut small),
        err
    );
    assert_eq!(
        Predictor3::new(l).encode_chunky_in_place(
            &mut [0; 32],
            FloatWidth::F32,
            ByteOrder::Little,
            &mut small
        ),
        err
    );
    assert_eq!(
        Predictor3::new(l).decode_chunky_in_place(
            &mut [0; 32],
            FloatWidth::F32,
            ByteOrder::Big,
            &mut small
        ),
        err
    );
}

#[test]
fn oversized_dirty_scratch_is_reused_and_its_tail_left_untouched() {
    const SENTINEL: u8 = 0xA5;
    for spp in [1usize, 3, 4] {
        for (w, h) in thin(SHAPES, 3) {
            let l = lay(w, h, spp);
            let n = w * h * spp;

            // f32
            let src = f32_tile(n, (w * 7 + h + spp) as u64);
            let le: Vec<[u8; 4]> = src.iter().map(|v| v.to_le_bytes()).collect();
            let want = ref_encode(&le, l);
            let need = Predictor3::new(l).scratch_len(FloatWidth::F32);
            let mut scratch = vec![SENTINEL; need + 13];
            let mut encoded = vec![0u8; n * 4];
            Predictor3::new(l)
                .encode_from_planar(&src, &mut encoded, &mut scratch)
                .unwrap();
            assert_eq!(encoded, want, "encode_from_planar spp={spp} {w}x{h}");
            assert!(scratch[need..].iter().all(|&x| x == SENTINEL));
            let mut decoded = vec![0f32; n];
            Predictor3::new(l)
                .decode_to_planar(&encoded, &mut decoded, &mut scratch)
                .unwrap();
            assert_eq!(bits32(&decoded), bits32(&src), "decode spp={spp} {w}x{h}");
            assert!(scratch[need..].iter().all(|&x| x == SENTINEL));
            let mut buf = chunky(&src, l, f32::to_le_bytes);
            let orig_chunky = buf.clone();
            Predictor3::new(l)
                .encode_chunky_in_place(&mut buf, FloatWidth::F32, ByteOrder::Little, &mut scratch)
                .unwrap();
            assert_eq!(buf, want, "encode_chunky_in_place spp={spp} {w}x{h}");
            assert!(scratch[need..].iter().all(|&x| x == SENTINEL));
            Predictor3::new(l)
                .decode_chunky_in_place(&mut buf, FloatWidth::F32, ByteOrder::Little, &mut scratch)
                .unwrap();
            assert_eq!(buf, orig_chunky, "decode_chunky_in_place spp={spp} {w}x{h}");
            assert!(scratch[need..].iter().all(|&x| x == SENTINEL));

            // f64
            let src64: Vec<f64> = src.iter().map(|&v| f64::from(v) * 1.5).collect();
            let need = Predictor3::new(l).scratch_len(FloatWidth::F64);
            let mut scratch = vec![SENTINEL; need + 5];
            let mut encoded = vec![0u8; n * 8];
            Predictor3::new(l)
                .encode_from_planar(&src64, &mut encoded, &mut scratch)
                .unwrap();
            let le: Vec<[u8; 8]> = src64.iter().map(|v| v.to_le_bytes()).collect();
            assert_eq!(encoded, ref_encode(&le, l));
            let mut decoded = vec![0f64; n];
            Predictor3::new(l)
                .decode_to_planar(&encoded, &mut decoded, &mut scratch)
                .unwrap();
            assert_eq!(bits64(&decoded), bits64(&src64));
            assert!(scratch[need..].iter().all(|&x| x == SENTINEL));

            // f16 bits
            let src16: Vec<u16> = src.iter().map(|&v| f32_to_f16_bits(v)).collect();
            let need = Predictor3::new(l).scratch_len(FloatWidth::F16);
            let mut scratch = vec![SENTINEL; need + 3];
            let mut encoded = vec![0u8; n * 2];
            Predictor3::new(l)
                .encode_from_planar(&src16, &mut encoded, &mut scratch)
                .unwrap();
            let le: Vec<[u8; 2]> = src16.iter().map(|v| v.to_le_bytes()).collect();
            assert_eq!(encoded, ref_encode(&le, l));
            let mut decoded = vec![0u16; n];
            Predictor3::new(l)
                .decode_to_planar(&encoded, &mut decoded, &mut scratch)
                .unwrap();
            assert_eq!(decoded, src16);
            assert!(scratch[need..].iter().all(|&x| x == SENTINEL));
        }
    }
}

#[test]
fn short_scratch_is_rejected_before_any_output_is_written() {
    let l = lay(9, 2, 3);
    let n = 9 * 2 * 3;
    let row = Predictor3::new(l).scratch_len(FloatWidth::F32);
    let short = Err(Error::BufferTooSmall {
        buffer: BufferRole::Scratch,
        needed: row,
        got: row - 1,
    });
    let src = f32_tile(n, 3);
    let mut encoded = vec![0u8; n * 4];
    enc(&src, l, &mut encoded).unwrap();

    let mut scratch = vec![0u8; row - 1];
    let mut dst = vec![0x55u8; n * 4];
    assert_eq!(
        Predictor3::new(l).encode_from_planar(&src, &mut dst, &mut scratch),
        short
    );
    assert!(
        dst.iter().all(|&b| b == 0x55),
        "dst written before scratch check"
    );

    let mut out = vec![7.0f32; n];
    assert_eq!(
        Predictor3::new(l).decode_to_planar(&encoded, &mut out, &mut scratch),
        short
    );
    assert!(out.iter().all(|&v| v == 7.0));

    let mut buf = encoded.clone();
    assert_eq!(
        Predictor3::new(l).encode_chunky_in_place(
            &mut buf,
            FloatWidth::F32,
            ByteOrder::Little,
            &mut scratch
        ),
        short
    );
    assert_eq!(buf, encoded);
    assert_eq!(
        Predictor3::new(l).decode_chunky_in_place(
            &mut buf,
            FloatWidth::F32,
            ByteOrder::Big,
            &mut scratch
        ),
        short
    );
    assert_eq!(buf, encoded);

    assert!(
        Predictor3::new(l)
            .decode_to_planar(&[0; 432], &mut [0f64; 54], &mut [0; 215])
            .is_err()
    );
    assert!(
        Predictor3::new(l)
            .decode_to_planar(&[0; 108], &mut [0u16; 54], &mut [0; 53])
            .is_err()
    );
    assert!(
        Predictor3::new(l)
            .encode_from_planar(&[0u16; 54], &mut [0; 108], &mut [])
            .is_err()
    );
    assert!(
        Predictor3::new(l)
            .encode_from_planar(&[0f64; 54], &mut [0; 432], &mut [])
            .is_err()
    );
}

#[test]
fn hostile_layouts_with_tiny_buffers_are_rejected() {
    // Representable but absurd layouts (rows of ~usize::MAX / 16 bytes) with tiny buffers must
    // be rejected by the length checks. (Sizes scale with the pointer width so the test also
    // runs on 32-bit targets.)
    for l in [
        lay(usize::MAX / 128, 1, 1),
        lay(1 << 10, 1 << 10, 3),
        lay(1, usize::MAX / 128, 1),
    ] {
        // A tiny scratch: sizing it with `scratch_len` here would itself be a huge allocation.
        let mut scratch = [0u8; 64];
        assert!(matches!(
            Predictor3::new(l).decode_to_planar(&[0; 64], &mut [0f32; 16], &mut scratch),
            Err(Error::BufferTooSmall { .. })
        ));
        assert!(
            Predictor3::new(l)
                .decode_to_planar(&[0; 64], &mut [0f64; 8], &mut scratch)
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .decode_to_planar(&[0; 64], &mut [0u16; 32], &mut scratch)
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .decode_to_planar_in_place(&mut [0; 64], &mut [0f32; 16])
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .encode_from_planar(&[0f32; 16], &mut [0; 64], &mut scratch)
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .encode_from_planar(&[0f64; 8], &mut [0; 64], &mut scratch)
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .encode_chunky_in_place(
                    &mut [0; 64],
                    FloatWidth::F32,
                    ByteOrder::Little,
                    &mut scratch
                )
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .decode_chunky_in_place(&mut [0; 64], FloatWidth::F32, ByteOrder::Big, &mut scratch)
                .is_err()
        );
    }
}

/// Encoded bytes and decoded values must not depend on where the byte buffer starts
/// (NEON/AVX2/wasm loads are unaligned; this catches any hidden alignment assumption), and
/// bytes around the active region must be untouched.
#[test]
fn misaligned_byte_buffers_encode_and_decode_identically_with_untouched_margins() {
    const PAD: u8 = 0xC7;
    for spp in [1usize, 3, 4] {
        for (w, h) in thin(SHAPES, 4) {
            let l = lay(w, h, spp);
            let n = w * h * spp;
            let src = f32_tile(n, (w + 3 * h + 11 * spp) as u64);
            let le: Vec<[u8; 4]> = src.iter().map(|v| v.to_le_bytes()).collect();
            let want = ref_encode(&le, l);
            let len = n * 4;
            for off in offsets() {
                let mut backing = vec![PAD; off + len + 17];
                let region = &mut backing[off..off + len];
                enc(&src, l, region).unwrap();
                assert_eq!(region, &want[..], "encode spp={spp} {w}x{h} off={off}");
                assert!(backing[..off].iter().all(|&b| b == PAD));
                assert!(backing[off + len..].iter().all(|&b| b == PAD));

                let mut decoded = vec![0f32; n];
                dec(&backing[off..off + len], l, &mut decoded).unwrap();
                assert_eq!(
                    bits32(&decoded),
                    bits32(&src),
                    "decode spp={spp} {w}x{h} off={off}"
                );

                let mut dec2 = vec![0f32; n];
                Predictor3::new(l)
                    .decode_to_planar_in_place(&mut backing[off..off + len], &mut dec2)
                    .unwrap();
                assert_eq!(
                    bits32(&dec2),
                    bits32(&src),
                    "in-place spp={spp} {w}x{h} off={off}"
                );
                assert!(backing[..off].iter().all(|&b| b == PAD));
                assert!(backing[off + len..].iter().all(|&b| b == PAD));
            }
        }
    }
}

#[test]
fn misaligned_typed_destinations_and_oversized_buffers_leave_tails_untouched() {
    for spp in [1usize, 3] {
        for (w, h) in thin(SHAPES, 3) {
            let l = lay(w, h, spp);
            let n = w * h * spp;
            let src = f32_tile(n, (w * h + spp) as u64);
            let mut encoded = vec![0u8; n * 4 + 9];
            encoded[n * 4..].fill(0xEE);
            enc(&src, l, &mut encoded).unwrap();
            assert!(
                encoded[n * 4..].iter().all(|&b| b == 0xEE),
                "encode wrote past tile"
            );
            for off in 0..8usize {
                // dst starting at an odd element offset (not 16/32-byte aligned).
                let mut backing = vec![f32::from_bits(0xDEAD_BEEF); off + n + 5];
                dec(&encoded, l, &mut backing[off..]).unwrap();
                assert_eq!(bits32(&backing[off..off + n]), bits32(&src));
                assert!(backing[..off].iter().all(|v| v.to_bits() == 0xDEAD_BEEF));
                assert!(
                    backing[off + n..]
                        .iter()
                        .all(|v| v.to_bits() == 0xDEAD_BEEF)
                );
            }
        }
    }
}

#[test]
fn row_wise_and_row_codec_match_whole_tile_bit_for_bit() {
    for spp in [1usize, 2, 3, 4, 5] {
        for &(w, h) in &[(0, 3), (1, 2), (7, 3), (16, 2), (33, 3), (64, 2)] {
            let l = lay(w, h, spp);
            let row_l = Layout::row(w, spp).unwrap();
            let codec = Predictor3::new(l);
            assert_eq!(codec.width(), w);
            assert_eq!(codec.samples_per_pixel(), spp);
            assert_eq!(codec.samples_per_row(), w * spp);
            let n = w * h * spp;
            let pixels = w * h;

            // f32
            let src32 = f32_tile(n, (w * 11 + h * 5 + spp) as u64);
            let mut tile_enc = vec![0u8; l.float_byte_len(FloatWidth::F32)];
            let mut scratch = vec![0u8; codec.scratch_len_for::<f32>()];
            assert_eq!(
                codec.row_bytes_for::<f32>(),
                codec.row_bytes(FloatWidth::F32)
            );
            assert_eq!(
                codec.scratch_len_for::<f32>(),
                codec.scratch_len(FloatWidth::F32)
            );
            Predictor3::new(l)
                .encode_from_planar(&src32, &mut tile_enc, &mut scratch)
                .unwrap();

            let rb = codec.row_bytes_for::<f32>();
            let chunky_le = ChunkyRowCodec::new(l, FloatWidth::F32, ByteOrder::Little);
            let chunky_be = ChunkyRowCodec::new(l, FloatWidth::F32, ByteOrder::Big);
            assert_eq!(chunky_le.width(), w);
            assert_eq!(chunky_le.samples_per_pixel(), spp);
            assert_eq!(chunky_le.samples_per_row(), w * spp);
            assert_eq!(chunky_le.float_width(), FloatWidth::F32);
            assert_eq!(chunky_le.byte_order(), ByteOrder::Little);
            assert_eq!(chunky_le.row_bytes(), rb);
            assert_eq!(chunky_le.scratch_len(), rb);
            assert_eq!(chunky_be.byte_order(), ByteOrder::Big);

            let mut row_enc_all = vec![0u8; tile_enc.len()];
            let mut row_planar = vec![0f32; codec.samples_per_row()];
            let mut row_dec_copy = vec![0f32; codec.samples_per_row()];
            let mut row_dec_ip = vec![0f32; codec.samples_per_row()];

            for y in 0..h {
                for b in 0..spp {
                    for x in 0..w {
                        row_planar[b * w + x] = src32[b * pixels + y * w + x];
                    }
                }
                let enc_slice = &mut row_enc_all[y * rb..(y + 1) * rb];
                codec
                    .encode_row_from_planar(&row_planar, enc_slice, &mut scratch)
                    .unwrap();
                assert_eq!(enc_slice, &tile_enc[y * rb..(y + 1) * rb]);

                // Decode leaving src intact
                codec
                    .decode_row_to_planar(enc_slice, &mut row_dec_copy, &mut scratch)
                    .unwrap();
                assert_eq!(bits32(&row_dec_copy), bits32(&row_planar));

                // Decode in place (consumes buffer)
                let mut ip_buf = enc_slice.to_vec();
                codec
                    .decode_row_to_planar_in_place(&mut ip_buf, &mut row_dec_ip)
                    .unwrap();
                assert_eq!(bits32(&row_dec_ip), bits32(&row_planar));

                // Chunky in-place row encode & decode (LE and BE) via Predictor3 & ChunkyRowCodec
                let mut orig_le = Vec::with_capacity(rb);
                for x in 0..w {
                    for b in 0..spp {
                        orig_le.extend_from_slice(&row_planar[b * w + x].to_le_bytes());
                    }
                }
                let mut chunky_row = orig_le.clone();
                codec
                    .encode_row_chunky_in_place(
                        &mut chunky_row,
                        FloatWidth::F32,
                        ByteOrder::Little,
                        &mut scratch,
                    )
                    .unwrap();
                assert_eq!(chunky_row, enc_slice);
                codec
                    .decode_row_chunky_in_place(
                        &mut chunky_row,
                        FloatWidth::F32,
                        ByteOrder::Little,
                        &mut scratch,
                    )
                    .unwrap();
                assert_eq!(chunky_row, orig_le);

                let orig_be = swap_elements(&orig_le, 4);
                let mut be_row = orig_be.clone();
                chunky_be
                    .encode_row_in_place(&mut be_row, &mut scratch)
                    .unwrap();
                assert_eq!(be_row, enc_slice);
                chunky_be
                    .decode_row_in_place(&mut be_row, &mut scratch)
                    .unwrap();
                assert_eq!(be_row, orig_be);

                // Free-function chunky row encode/decode
                let mut row_be = orig_be.clone();
                Predictor3::new(row_l)
                    .encode_row_chunky_in_place(
                        &mut row_be,
                        FloatWidth::F32,
                        ByteOrder::Big,
                        &mut scratch,
                    )
                    .unwrap();
                assert_eq!(row_be, enc_slice);
                Predictor3::new(row_l)
                    .decode_row_chunky_in_place(
                        &mut row_be,
                        FloatWidth::F32,
                        ByteOrder::Big,
                        &mut scratch,
                    )
                    .unwrap();
                assert_eq!(row_be, orig_be);
            }

            // f64 + f16 via row methods (with trailing sentinel bytes)
            let src64: Vec<f64> = src32.iter().map(|&v| f64::from(v) * 1.25).collect();
            let mut tile64 = vec![0u8; l.float_byte_len(FloatWidth::F64)];
            let mut scratch64 = vec![0u8; Predictor3::new(l).scratch_len(FloatWidth::F64)];
            Predictor3::new(l)
                .encode_from_planar(&src64, &mut tile64, &mut scratch64)
                .unwrap();
            let rb64 = codec.row_bytes_for::<f64>();
            for y in 0..h {
                let mut row_in = vec![0f64; w * spp];
                for b in 0..spp {
                    for x in 0..w {
                        row_in[b * w + x] = src64[b * pixels + y * w + x];
                    }
                }
                let mut enc_row = vec![0xCCu8; rb64 + 5];
                Predictor3::new(row_l)
                    .encode_row_from_planar(&row_in, &mut enc_row, &mut scratch64)
                    .unwrap();
                assert_eq!(&enc_row[..rb64], &tile64[y * rb64..(y + 1) * rb64]);
                assert!(enc_row[rb64..].iter().all(|&b| b == 0xCC));

                let mut dec_row = vec![f64::from_bits(0xDEAD_BEEF_CAFE_BABE); w * spp + 3];
                Predictor3::new(row_l)
                    .decode_row_to_planar(&enc_row, &mut dec_row, &mut scratch64)
                    .unwrap();
                assert_eq!(bits64(&dec_row[..w * spp]), bits64(&row_in));
                assert!(
                    dec_row[w * spp..]
                        .iter()
                        .all(|v| v.to_bits() == 0xDEAD_BEEF_CAFE_BABE)
                );

                let mut dec_ip = vec![0f64; w * spp];
                Predictor3::new(row_l)
                    .decode_row_to_planar_in_place(&mut enc_row, &mut dec_ip)
                    .unwrap();
                assert_eq!(bits64(&dec_ip), bits64(&row_in));
                assert!(enc_row[rb64..].iter().all(|&b| b == 0xCC));
            }

            let src16: Vec<u16> = src32.iter().map(|&v| f32_to_f16_bits(v)).collect();
            let mut tile16 = vec![0u8; l.float_byte_len(FloatWidth::F16)];
            let mut scratch16 = vec![0u8; Predictor3::new(l).scratch_len(FloatWidth::F16)];
            Predictor3::new(l)
                .encode_from_planar(&src16, &mut tile16, &mut scratch16)
                .unwrap();
            let rb16 = codec.row_bytes_for::<u16>();
            for y in 0..h {
                let mut row_in = vec![0u16; w * spp];
                for b in 0..spp {
                    for x in 0..w {
                        row_in[b * w + x] = src16[b * pixels + y * w + x];
                    }
                }
                let mut enc_row = vec![0u8; rb16];
                Predictor3::new(row_l)
                    .encode_row_from_planar(&row_in, &mut enc_row, &mut scratch16)
                    .unwrap();
                assert_eq!(enc_row, &tile16[y * rb16..(y + 1) * rb16]);
                let mut dec_row = vec![0u16; w * spp];
                Predictor3::new(row_l)
                    .decode_row_to_planar(&enc_row, &mut dec_row, &mut scratch16)
                    .unwrap();
                assert_eq!(dec_row, row_in);
                let mut dec_ip = vec![0u16; w * spp];
                Predictor3::new(row_l)
                    .decode_row_to_planar_in_place(&mut enc_row, &mut dec_ip)
                    .unwrap();
                assert_eq!(dec_ip, row_in);
            }
        }
    }
}

#[test]
fn row_wise_rejects_short_buffers_without_writing() {
    let l = lay(6, 0, 3); // height == 0 ignored for single-row operations
    let spr = l.samples_per_row();
    let rb = l.float_row_bytes(FloatWidth::F32);
    let mut dst_f = vec![9.0f32; spr];
    let mut dst_b = vec![0x77u8; rb];
    let mut scratch = vec![0u8; rb];
    let mut short_scratch = vec![0u8; rb - 1];

    // Short src
    assert_eq!(
        Predictor3::new(l).decode_row_to_planar(&vec![0u8; rb - 1], &mut dst_f, &mut scratch),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::Input,
            needed: rb,
            got: rb - 1,
        })
    );
    // Short dst
    assert_eq!(
        Predictor3::new(l).decode_row_to_planar(
            &vec![0u8; rb],
            &mut dst_f[..spr - 1],
            &mut scratch
        ),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::Output,
            needed: spr,
            got: spr - 1,
        })
    );
    // Short scratch
    assert_eq!(
        Predictor3::new(l).decode_row_to_planar(&vec![0u8; rb], &mut dst_f, &mut short_scratch),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::Scratch,
            needed: rb,
            got: rb - 1,
        })
    );
    assert!(dst_f.iter().all(|&v| v == 9.0));

    // In-place decode short buf / short dst
    let mut ip_buf = vec![0x33u8; rb];
    assert_eq!(
        Predictor3::new(l).decode_row_to_planar_in_place(&mut ip_buf[..rb - 1], &mut dst_f),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::Input,
            needed: rb,
            got: rb - 1,
        })
    );
    assert_eq!(
        Predictor3::new(l).decode_row_to_planar_in_place(&mut ip_buf, &mut dst_f[..spr - 1]),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::Output,
            needed: spr,
            got: spr - 1,
        })
    );
    assert!(ip_buf.iter().all(|&b| b == 0x33));
    assert!(dst_f.iter().all(|&v| v == 9.0));

    // Encode/decode short scratch / dst / src
    assert_eq!(
        Predictor3::new(l).encode_row_from_planar(&dst_f, &mut dst_b, &mut short_scratch),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::Scratch,
            needed: rb,
            got: rb - 1,
        })
    );
    assert_eq!(
        Predictor3::new(l).encode_row_chunky_in_place(
            &mut dst_b,
            FloatWidth::F32,
            ByteOrder::Little,
            &mut short_scratch
        ),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::Scratch,
            needed: rb,
            got: rb - 1,
        })
    );
    assert_eq!(
        Predictor3::new(l).decode_row_chunky_in_place(
            &mut dst_b,
            FloatWidth::F32,
            ByteOrder::Big,
            &mut short_scratch
        ),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::Scratch,
            needed: rb,
            got: rb - 1,
        })
    );
    assert_eq!(
        Predictor3::new(l).decode_row_chunky_in_place(
            &mut dst_b[..rb - 1],
            FloatWidth::F32,
            ByteOrder::Big,
            &mut scratch
        ),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::InPlace,
            needed: rb,
            got: rb - 1,
        })
    );
    assert!(dst_b.iter().all(|&b| b == 0x77));
}

#[test]
fn row_wise_misaligned_subslices_leave_guard_margins_untouched() {
    const PAD: u8 = 0xB3;
    const F32_PAD: u32 = 0xDEAD_BEEF;
    const F64_PAD: u64 = 0xDEAD_BEEF_CAFE_BABE;
    const U16_PAD: u16 = 0xA55A;

    for spp in [1usize, 3, 4] {
        for w in thin(&[1usize, 7, 15, 16, 17, 32, 33, 48, 49], 3) {
            let l = Layout::row(w, spp).unwrap();
            let codec = Predictor3::new(l);
            let spr = codec.samples_per_row();

            // f32
            let src32 = f32_tile(spr, (w * 37 + spp * 13) as u64);
            let rb32 = codec.row_bytes(FloatWidth::F32);
            let mut want32 = vec![0u8; rb32];
            let mut scratch32 = vec![0u8; rb32];
            codec
                .encode_row_from_planar(&src32, &mut want32, &mut scratch32)
                .unwrap();

            for off in offsets() {
                let mut enc_buf = vec![PAD; off + rb32 + 9];
                let mut scr_buf = vec![PAD; off + rb32 + 9];
                codec
                    .encode_row_from_planar(&src32, &mut enc_buf[off..], &mut scr_buf[off..])
                    .unwrap();
                assert_eq!(&enc_buf[off..off + rb32], &want32[..]);
                assert!(enc_buf[..off].iter().all(|&b| b == PAD));
                assert!(enc_buf[off + rb32..].iter().all(|&b| b == PAD));
                assert!(scr_buf[..off].iter().all(|&b| b == PAD));
                assert!(scr_buf[off + rb32..].iter().all(|&b| b == PAD));

                let d_off = off % 7;
                let mut dec_buf = vec![f32::from_bits(F32_PAD); d_off + spr + 5];
                codec
                    .decode_row_to_planar(
                        &enc_buf[off..],
                        &mut dec_buf[d_off..],
                        &mut scr_buf[off..],
                    )
                    .unwrap();
                assert_eq!(bits32(&dec_buf[d_off..d_off + spr]), bits32(&src32));
                assert!(dec_buf[..d_off].iter().all(|v| v.to_bits() == F32_PAD));
                assert!(
                    dec_buf[d_off + spr..]
                        .iter()
                        .all(|v| v.to_bits() == F32_PAD)
                );

                let mut dec_ip = vec![f32::from_bits(F32_PAD); d_off + spr + 5];
                codec
                    .decode_row_to_planar_in_place(&mut enc_buf[off..], &mut dec_ip[d_off..])
                    .unwrap();
                assert_eq!(bits32(&dec_ip[d_off..d_off + spr]), bits32(&src32));
                assert!(enc_buf[..off].iter().all(|&b| b == PAD));
                assert!(enc_buf[off + rb32..].iter().all(|&b| b == PAD));
                assert!(dec_ip[..d_off].iter().all(|v| v.to_bits() == F32_PAD));
                assert!(dec_ip[d_off + spr..].iter().all(|v| v.to_bits() == F32_PAD));
            }

            // f64 & f16 (u16) for single-band SIMD paths
            if spp == 1 {
                let src64: Vec<f64> = src32.iter().map(|&v| f64::from(v) * 1.5).collect();
                let rb64 = codec.row_bytes(FloatWidth::F64);
                let mut want64 = vec![0u8; rb64];
                let mut scratch64 = vec![0u8; rb64];
                codec
                    .encode_row_from_planar(&src64, &mut want64, &mut scratch64)
                    .unwrap();

                let src16: Vec<u16> = src32.iter().map(|&v| f32_to_f16_bits(v)).collect();
                let rb16 = codec.row_bytes(FloatWidth::F16);
                let mut want16 = vec![0u8; rb16];
                let mut scratch16 = vec![0u8; rb16];
                codec
                    .encode_row_from_planar(&src16, &mut want16, &mut scratch16)
                    .unwrap();

                for off in thin(&offsets(), 4) {
                    let mut enc64 = vec![PAD; off + rb64 + 7];
                    let mut scr64 = vec![PAD; off + rb64 + 7];
                    codec
                        .encode_row_from_planar(&src64, &mut enc64[off..], &mut scr64[off..])
                        .unwrap();
                    assert_eq!(&enc64[off..off + rb64], &want64[..]);
                    let mut dec64 = vec![f64::from_bits(F64_PAD); 3 + spr + 3];
                    codec
                        .decode_row_to_planar_in_place(&mut enc64[off..], &mut dec64[3..])
                        .unwrap();
                    assert_eq!(bits64(&dec64[3..3 + spr]), bits64(&src64));
                    assert!(enc64[..off].iter().all(|&b| b == PAD));
                    assert!(enc64[off + rb64..].iter().all(|&b| b == PAD));
                    assert!(dec64[..3].iter().all(|v| v.to_bits() == F64_PAD));
                    assert!(dec64[3 + spr..].iter().all(|v| v.to_bits() == F64_PAD));

                    let mut enc16 = vec![PAD; off + rb16 + 7];
                    let mut scr16 = vec![PAD; off + rb16 + 7];
                    codec
                        .encode_row_from_planar(&src16, &mut enc16[off..], &mut scr16[off..])
                        .unwrap();
                    assert_eq!(&enc16[off..off + rb16], &want16[..]);
                    let mut dec16 = vec![U16_PAD; 3 + spr + 3];
                    codec
                        .decode_row_to_planar_in_place(&mut enc16[off..], &mut dec16[3..])
                        .unwrap();
                    assert_eq!(&dec16[3..3 + spr], &src16[..]);
                    assert!(enc16[..off].iter().all(|&b| b == PAD));
                    assert!(enc16[off + rb16..].iter().all(|&b| b == PAD));
                    assert!(dec16[..3].iter().all(|&v| v == U16_PAD));
                    assert!(dec16[3 + spr..].iter().all(|&v| v == U16_PAD));
                }
            }
        }
    }
}

/// Independent reference encoder for a chunky raw tile of `B`-byte samples in `order`.
fn ref_encode_chunky<const B: usize>(src: &[u8], l: Layout, order: ByteOrder) -> Vec<u8> {
    let (w, h, spp) = (l.width(), l.height(), l.samples_per_pixel());
    let spr = w * spp;
    let row_bytes = spr * B;
    let mut out = vec![0u8; row_bytes * h];
    for y in 0..h {
        let row_src = &src[y * row_bytes..(y + 1) * row_bytes];
        let mut planes = vec![0u8; row_bytes];
        for i in 0..spr {
            let sample = &row_src[i * B..(i + 1) * B];
            for k in 0..B {
                planes[k * spr + i] = match order {
                    ByteOrder::Little if B == 16 => {
                        let component = &sample[(k / 8) * 8..];
                        component[7 - k % 8]
                    }
                    ByteOrder::Little => sample[B - 1 - k],
                    ByteOrder::Big => sample[k],
                };
            }
        }
        for i in 0..row_bytes {
            out[y * row_bytes + i] = if i < spp {
                planes[i]
            } else {
                planes[i].wrapping_sub(planes[i - spp])
            };
        }
    }
    out
}

#[test]
fn cf64_cross_endian_preserves_real_and_imaginary_components() {
    let l = lay(1, 1, 1);
    let le = [1.0f64.to_le_bytes(), 2.0f64.to_le_bytes()].concat();
    let be = [1.0f64.to_be_bytes(), 2.0f64.to_be_bytes()].concat();
    let mut buf = le.clone();
    enc_chunky(&mut buf, l, FloatWidth::CF64, ByteOrder::Little).unwrap();
    dec_chunky(&mut buf, l, FloatWidth::CF64, ByteOrder::Big).unwrap();
    assert_eq!(buf, be);
    enc_chunky(&mut buf, l, FloatWidth::CF64, ByteOrder::Big).unwrap();
    dec_chunky(&mut buf, l, FloatWidth::CF64, ByteOrder::Little).unwrap();
    assert_eq!(buf, le);
}

#[test]
fn cf64_known_answer_le_and_be_match_reference() {
    let l = lay(2, 1, 1);
    // Two 16-byte CFloat64 samples: (1.0 + 2.0i) and (3.0 - 0.5i) in little-endian bytes.
    let mut orig_le = Vec::with_capacity(32);
    orig_le.extend_from_slice(&1.0f64.to_le_bytes());
    orig_le.extend_from_slice(&2.0f64.to_le_bytes());
    orig_le.extend_from_slice(&3.0f64.to_le_bytes());
    orig_le.extend_from_slice(&(-0.5f64).to_le_bytes());
    let orig_be = swap_elements(&orig_le, 8);

    let want = ref_encode_chunky::<16>(&orig_le, l, ByteOrder::Little);
    assert_eq!(want, ref_encode_chunky::<16>(&orig_be, l, ByteOrder::Big));

    for (orig, order) in [(&orig_le, ByteOrder::Little), (&orig_be, ByteOrder::Big)] {
        let mut buf = orig.clone();
        enc_chunky(&mut buf, l, FloatWidth::CF64, order).unwrap();
        assert_eq!(buf, want, "encode {order:?}");
        dec_chunky(&mut buf, l, FloatWidth::CF64, order).unwrap();
        assert_eq!(buf, *orig, "decode {order:?}");
    }
}

#[test]
fn cf64_differential_roundtrip_across_spp_widths_and_byte_orders() {
    let widths = thin(
        &[0usize, 1, 2, 3, 7, 15, 16, 17, 31, 33, 63, 64, 65, 130],
        2,
    );
    for spp in [1usize, 2, 3, 4, 5] {
        for &w in &widths {
            let h = 3;
            let l = lay(w, h, spp);
            let row_l = Layout::row(w, spp).unwrap();
            let total = l.float_byte_len(FloatWidth::CF64);
            let rb = l.float_row_bytes(FloatWidth::CF64);
            assert_eq!(total, w * h * spp * 16);
            assert_eq!(rb, w * spp * 16);
            assert_eq!(Predictor3::new(l).scratch_len(FloatWidth::CF64), rb);

            let orig_le = bytes(total, (w * 37 + spp * 13 + 7) as u64);
            let orig_be = swap_elements(&orig_le, 8);
            let want = ref_encode_chunky::<16>(&orig_le, l, ByteOrder::Little);
            assert_eq!(
                want,
                ref_encode_chunky::<16>(&orig_be, l, ByteOrder::Big),
                "LE/BE encoded parity w={w} spp={spp}"
            );

            for (orig, order) in [(&orig_le, ByteOrder::Little), (&orig_be, ByteOrder::Big)] {
                // Whole-tile chunky in-place
                let mut tile = orig.clone();
                let mut scratch = vec![0xA5u8; rb + 11];
                Predictor3::new(l)
                    .encode_chunky_in_place(&mut tile, FloatWidth::CF64, order, &mut scratch)
                    .unwrap();
                assert_eq!(tile, want, "tile encode w={w} spp={spp} {order:?}");
                assert!(scratch[rb..].iter().all(|&b| b == 0xA5));

                Predictor3::new(l)
                    .decode_chunky_in_place(&mut tile, FloatWidth::CF64, order, &mut scratch)
                    .unwrap();
                assert_eq!(tile, *orig, "tile decode w={w} spp={spp} {order:?}");
                assert!(scratch[rb..].iter().all(|&b| b == 0xA5));

                // ChunkyRowCodec streaming row-by-row
                let codec = ChunkyRowCodec::new(l, FloatWidth::CF64, order);
                assert_eq!(codec.width(), w);
                assert_eq!(codec.samples_per_pixel(), spp);
                assert_eq!(codec.samples_per_row(), w * spp);
                assert_eq!(codec.float_width(), FloatWidth::CF64);
                assert_eq!(codec.byte_order(), order);
                assert_eq!(codec.row_bytes(), rb);
                assert_eq!(codec.scratch_len(), rb);

                let mut streamed = orig.clone();
                if rb > 0 {
                    for row in streamed.chunks_exact_mut(rb) {
                        codec.encode_row_in_place(row, &mut scratch).unwrap();
                    }
                    assert_eq!(
                        streamed, want,
                        "ChunkyRowCodec encode w={w} spp={spp} {order:?}"
                    );
                    for row in streamed.chunks_exact_mut(rb) {
                        codec.decode_row_in_place(row, &mut scratch).unwrap();
                    }
                    assert_eq!(
                        streamed, *orig,
                        "ChunkyRowCodec decode w={w} spp={spp} {order:?}"
                    );
                } else {
                    codec.encode_row_in_place(&mut [], &mut scratch).unwrap();
                    codec.decode_row_in_place(&mut [], &mut scratch).unwrap();
                }

                // Single-row Predictor3 methods
                if rb > 0 {
                    let row_codec = Predictor3::new(row_l);
                    assert_eq!(row_codec.row_bytes(FloatWidth::CF64), rb);
                    assert_eq!(row_codec.scratch_len(FloatWidth::CF64), rb);

                    let mut r = orig[..rb].to_vec();
                    Predictor3::new(row_l)
                        .encode_row_chunky_in_place(&mut r, FloatWidth::CF64, order, &mut scratch)
                        .unwrap();
                    assert_eq!(r, want[..rb]);
                    Predictor3::new(row_l)
                        .decode_row_chunky_in_place(&mut r, FloatWidth::CF64, order, &mut scratch)
                        .unwrap();
                    assert_eq!(r, orig[..rb]);
                }
            }
        }
    }
}

#[test]
fn cf64_misaligned_buffers_and_short_buffer_errors() {
    const PAD: u8 = 0xD3;
    let l = lay(19, 2, 3);
    let total = l.float_byte_len(FloatWidth::CF64);
    let rb = l.float_row_bytes(FloatWidth::CF64);
    let orig = bytes(total, 9001);
    let want = ref_encode_chunky::<16>(&orig, l, ByteOrder::Little);

    for off in thin(&offsets(), 4) {
        let mut backing = vec![PAD; off + total + 13];
        backing[off..off + total].copy_from_slice(&orig);
        let mut scratch = vec![PAD; off + rb + 7];
        Predictor3::new(l)
            .encode_chunky_in_place(
                &mut backing[off..],
                FloatWidth::CF64,
                ByteOrder::Little,
                &mut scratch[off..],
            )
            .unwrap();
        assert_eq!(&backing[off..off + total], &want[..]);
        assert!(backing[..off].iter().all(|&b| b == PAD));
        assert!(backing[off + total..].iter().all(|&b| b == PAD));

        Predictor3::new(l)
            .decode_chunky_in_place(
                &mut backing[off..],
                FloatWidth::CF64,
                ByteOrder::Little,
                &mut scratch[off..],
            )
            .unwrap();
        assert_eq!(&backing[off..off + total], &orig[..]);
        assert!(backing[..off].iter().all(|&b| b == PAD));
        assert!(backing[off + total..].iter().all(|&b| b == PAD));
    }

    // Short buffer and short scratch errors leave buffers untouched.
    let mut short_buf = vec![0x77u8; total - 1];
    let mut scratch = vec![0u8; rb];
    assert_eq!(
        Predictor3::new(l).encode_chunky_in_place(
            &mut short_buf,
            FloatWidth::CF64,
            ByteOrder::Little,
            &mut scratch
        ),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::InPlace,
            needed: total,
            got: total - 1,
        })
    );
    assert!(short_buf.iter().all(|&b| b == 0x77));

    let mut full_buf = vec![0x88u8; total];
    let mut short_scratch = vec![0u8; rb - 1];
    assert_eq!(
        Predictor3::new(l).decode_chunky_in_place(
            &mut full_buf,
            FloatWidth::CF64,
            ByteOrder::Big,
            &mut short_scratch
        ),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::Scratch,
            needed: rb,
            got: rb - 1,
        })
    );
    assert!(full_buf.iter().all(|&b| b == 0x88));
}

#[test]
fn chunky_into_matches_in_place() {
    let spps: &[usize] = if cfg!(miri) {
        &[1, 3]
    } else {
        &[1, 2, 3, 4, 5, 7]
    };
    let widths: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 7, 16, 17, 33]
    } else {
        (0..=65)
            .chain([127, 255, 256, 257, 511, 512, 513])
            .collect()
    };
    for width in [
        FloatWidth::F16,
        FloatWidth::F32,
        FloatWidth::F64,
        FloatWidth::CF64,
    ] {
        for order in [ByteOrder::Little, ByteOrder::Big] {
            for &spp in spps {
                for &w in &widths {
                    let layout = lay(w, 3, spp);
                    let codec = ChunkyRowCodec::new(layout, width, order);
                    let n = layout.float_byte_len(width);
                    let r = codec.row_bytes();
                    let src = bytes(n + 3, 1234);
                    let mut expected = src[1..=n].to_vec();
                    dec_chunky(&mut expected, layout, width, order).unwrap();
                    let mut scratch = vec![0xaa; r + 3];
                    let mut dst = vec![0xcc; n + 3];
                    let predictor = Predictor3::new(layout);
                    predictor
                        .decode(&src[1..], &mut dst[1..], width, order, &mut scratch[1..])
                        .unwrap();
                    assert_eq!(&dst[1..=n], expected);
                    assert_eq!(dst[0], 0xcc);
                    assert_eq!(&dst[n + 1..], &[0xcc; 2]);
                    for y in 0..3 {
                        let mut row = vec![0xdd; r + 2];
                        codec
                            .decode_row_into(&src[1 + y * r..], &mut row, &mut scratch[1..])
                            .unwrap();
                        assert_eq!(&row[..r], &expected[y * r..(y + 1) * r]);
                        assert_eq!(&row[r..], &[0xdd; 2]);
                        row.fill(0xdd);
                        predictor
                            .decode_row(
                                &src[1 + y * r..],
                                &mut row,
                                width,
                                order,
                                &mut scratch[1..],
                            )
                            .unwrap();
                        assert_eq!(&row[..r], &expected[y * r..(y + 1) * r]);
                        assert_eq!(&row[r..], &[0xdd; 2]);
                    }
                    assert_eq!(scratch[0], 0xaa);
                    assert_eq!(&scratch[r + 1..], &[0xaa; 2]);
                }
            }
        }
    }
}

#[test]
fn chunky_into_validates_before_writing() {
    let width = FloatWidth::CF64;
    let order = ByteOrder::Big;
    for height in [0, 2] {
        let layout = lay(3, height, 3);
        let codec = ChunkyRowCodec::new(layout, width, order);
        let r = codec.row_bytes();
        for single in [true, false] {
            let n = if single { r } else { r * height };
            for role in [BufferRole::Input, BufferRole::Output, BufferRole::Scratch] {
                let needed = if role == BufferRole::Scratch { r } else { n };
                if needed == 0 {
                    continue;
                }
                let src = vec![1; n - usize::from(role == BufferRole::Input)];
                let mut dst = vec![2; n - usize::from(role == BufferRole::Output)];
                let mut scratch = vec![3; r - usize::from(role == BufferRole::Scratch)];
                let result = if single {
                    codec.decode_row_into(&src, &mut dst, &mut scratch)
                } else {
                    Predictor3::new(layout).decode(&src, &mut dst, width, order, &mut scratch)
                };
                assert_eq!(
                    result,
                    Err(Error::BufferTooSmall {
                        buffer: role,
                        needed,
                        got: needed - 1
                    })
                );
                assert!(dst.iter().all(|&b| b == 2));
                assert!(scratch.iter().all(|&b| b == 3));
            }
        }
    }
}
