//! SIMD-vs-scalar parity for the row kernels. Each test runs the vector path (when the host
//! supports it) and the scalar path over awkward lengths and compares bytes exactly.

use super::bytes;
use crate::rows::*;
use crate::{ByteOrder, SampleWidth};

const LENS: &[usize] = &[
    0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97,
    127, 128, 129, 255, 256, 257, 1000,
];

fn pattern(len: usize, pattern: u8) -> Vec<u8> {
    (0..len)
        .map(|i| match pattern {
            0 => 0xFF,
            1 => 0x01,
            2 => 0x80,
            _ => ((i.wrapping_mul(59) ^ (i >> 3) ^ 0xC3) & 0xFF) as u8,
        })
        .collect()
}

#[test]
#[cfg_attr(miri, ignore = "exhaustive sweep; too slow under Miri")]
fn prefix_sum_scalar_roundtrips_horizontal_diff_across_strides_and_wrapping() {
    for stride in [1usize, 2, 3, 4, 5, 7, 8, 16] {
        for &len in LENS {
            if stride == 3 && len % 3 != 0 {
                continue; // rows are always whole pixels
            }
            for p in 0..4u8 {
                let orig = pattern(len, p);
                let mut diff = orig.clone();
                for i in (stride..len).rev() {
                    diff[i] = diff[i].wrapping_sub(diff[i - stride]);
                }
                prefix_sum_scalar(&mut diff, stride);
                assert_eq!(diff, orig, "stride={stride} len={len} pattern={p}");
            }
        }
    }
}

#[test]
fn prefix_sum_stride1_simd_matches_scalar_exhaustive_tails_and_wrapping() {
    let Some(tok) = SimdToken::detect() else {
        return;
    };
    for len in (0..=67).chain([127, 128, 129, 255, 256, 257]) {
        for p in 0..4u8 {
            let input = pattern(len, p);
            let (mut expected, mut got) = (input.clone(), input);
            prefix_sum_scalar(&mut expected, 1);
            prefix_sum_stride1(&mut got, Some(tok));
            assert_eq!(got, expected, "stride1 len={len} pattern={p}");
        }
    }
}

#[test]
fn prefix_sum_stride3_simd_matches_scalar_exhaustive_tails_and_wrapping() {
    let Some(tok) = SimdToken::detect() else {
        return;
    };
    for pixels in (0..=35).chain([47, 48, 49, 95, 96, 97, 100]) {
        let len = pixels * 3;
        for p in 0..4u8 {
            let input = pattern(len, p);
            let (mut expected, mut got) = (input.clone(), input);
            prefix_sum_scalar(&mut expected, 3);
            prefix_sum_stride3(&mut got, Some(tok));
            assert_eq!(got, expected, "stride3 pixels={pixels} pattern={p}");
        }
    }
}

#[test]
fn decode_row_p2_simd_matches_scalar_for_every_width_stride_and_byte_order() {
    let Some(tok) = SimdToken::detect() else {
        return;
    };
    for sw in [
        SampleWidth::One,
        SampleWidth::Two,
        SampleWidth::Four,
        SampleWidth::Eight,
    ] {
        let bps = sw.bytes();
        for spp in [1usize, 2, 3, 4, 5] {
            for bo in [ByteOrder::Little, ByteOrder::Big] {
                for w in 0..=40usize {
                    let input = bytes(w * spp * bps, (w * 31 + spp * 7 + bps) as u64);
                    let (mut simd, mut scalar) = (input.clone(), input);
                    decode_row_p2(&mut simd, spp, sw, bo, Some(tok));
                    decode_row_p2(&mut scalar, spp, sw, bo, None);
                    assert_eq!(simd, scalar, "decode bps={bps} spp={spp} {bo:?} w={w}");
                }
            }
        }
    }
}

#[test]
fn encode_row_p2_simd_matches_scalar_for_every_width_stride_and_byte_order() {
    let Some(tok) = SimdToken::detect() else {
        return;
    };
    for sw in [
        SampleWidth::One,
        SampleWidth::Two,
        SampleWidth::Four,
        SampleWidth::Eight,
    ] {
        let bps = sw.bytes();
        for spp in [1usize, 2, 3, 4, 5] {
            for bo in [ByteOrder::Little, ByteOrder::Big] {
                for w in (0..=40usize).chain([63, 64, 65, 100]) {
                    let input = bytes(w * spp * bps, (w * 13 + spp * 5 + bps) as u64);
                    let (mut simd, mut scalar) = (input.clone(), input);
                    encode_row_p2(&mut simd, spp, sw, bo, Some(tok));
                    encode_row_p2(&mut scalar, spp, sw, bo, None);
                    assert_eq!(simd, scalar, "encode bps={bps} spp={spp} {bo:?} w={w}");
                }
            }
        }
    }
}

#[test]
fn simd_token_is_zero_sized_and_tracks_detection() {
    assert_eq!(core::mem::size_of::<SimdToken>(), 0);
    if cfg!(deltiff_force_scalar) {
        assert!(SimdToken::detect().is_none());
    }
}

#[test]
fn diff_bytes_from_matches_scalar_across_strides_and_lengths() {
    for stride in [1usize, 2, 3, 4, 5, 8] {
        for &len in LENS {
            let src = bytes(len, len as u64 + 11);
            let mut got = vec![0u8; len];
            let mut got_scalar = vec![0u8; len];
            diff_bytes_from(&src, &mut got_scalar, stride, None);
            diff_bytes_from(&src, &mut got, stride, SimdToken::detect());
            assert_eq!(got, got_scalar, "simd vs scalar len={len} stride={stride}");
            let expected: Vec<u8> = (0..len)
                .map(|i| {
                    if i < stride {
                        src[i]
                    } else {
                        src[i].wrapping_sub(src[i - stride])
                    }
                })
                .collect();
            assert_eq!(got, expected, "stride={stride} len={len}");
        }
    }
}

#[test]
fn shuffle4_msb_first_simd_matches_scalar() {
    let Some(tok) = SimdToken::detect() else {
        return;
    };
    for n in (0..=70usize).chain([127, 128, 129, 1000]) {
        let src = bytes(n * 4, n as u64);
        let mut planes_simd = vec![vec![0u8; n]; 4];
        let mut planes_scalar = vec![vec![0u8; n]; 4];
        for (planes, simd) in [(&mut planes_simd, Some(tok)), (&mut planes_scalar, None)] {
            let mut it = planes.iter_mut().map(|v| v.as_mut_slice());
            let out: [&mut [u8]; 4] = std::array::from_fn(|_| it.next().unwrap());
            shuffle4_msb_first(&src, out, simd);
        }
        assert_eq!(planes_simd, planes_scalar, "n={n}");
        for i in 0..n {
            assert_eq!(planes_scalar[0][i], src[i * 4 + 3]);
            assert_eq!(planes_scalar[3][i], src[i * 4]);
        }
    }
}

#[test]
fn unshuffle_f32_simd_matches_scalar_across_widths() {
    let Some(tok) = SimdToken::detect() else {
        return;
    };
    for w in (0..=70usize).chain([127, 128, 129, 300]) {
        // Single band.
        let src = bytes(w * 4, w as u64 + 3);
        let planes = |s: &[u8], n: usize| -> [Vec<u8>; 4] {
            std::array::from_fn(|k| s[k * n..(k + 1) * n].to_vec())
        };
        let pl = planes(&src, w);
        let refs: [&[u8]; 4] = std::array::from_fn(|k| pl[k].as_slice());
        let (mut a, mut b) = (vec![0f32; w], vec![0f32; w]);
        unshuffle_row_f32_stride1(refs, &mut a, Some(tok));
        unshuffle_row_f32_stride1(refs, &mut b, None);
        let (a, b): (Vec<u32>, Vec<u32>) = (
            a.iter().map(|v| v.to_bits()).collect(),
            b.iter().map(|v| v.to_bits()).collect(),
        );
        assert_eq!(a, b, "stride1 w={w}");

        // Three bands.
        let src = bytes(w * 12, w as u64 + 5);
        let pl = planes(&src, w * 3);
        let refs: [&[u8]; 4] = std::array::from_fn(|k| pl[k].as_slice());
        let mut simd = [vec![0f32; w], vec![0f32; w], vec![0f32; w]];
        let mut scalar = [vec![0f32; w], vec![0f32; w], vec![0f32; w]];
        for (out, flag) in [(&mut simd, Some(tok)), (&mut scalar, None)] {
            let [o0, o1, o2] = out;
            unshuffle_row_f32_stride3(refs, [o0, o1, o2], flag);
        }
        for b in 0..3 {
            let sb: Vec<u32> = simd[b].iter().map(|v| v.to_bits()).collect();
            let cb: Vec<u32> = scalar[b].iter().map(|v| v.to_bits()).collect();
            assert_eq!(sb, cb, "stride3 w={w} band={b}");
        }
    }
}

/// Issue #1: vector kernels on subslices starting at every offset in `0..32`, with tails of
/// every residue, must match the scalar path bit-for-bit (unaligned loads/stores on NEON,
/// AVX2 and wasm `simd128`).
#[test]
fn row_kernels_on_misaligned_subslices_match_scalar() {
    let Some(tok) = SimdToken::detect() else {
        return;
    };
    for off in 0..32usize {
        for len in [15usize, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 96, 129] {
            let backing = bytes(off + len * 32 + 8, (off * 1000 + len) as u64);

            let (mut a, mut b) = (backing.clone(), backing.clone());
            prefix_sum_stride1(&mut a[off..off + len], Some(tok));
            prefix_sum_scalar(&mut b[off..off + len], 1);
            assert_eq!(a, b, "prefix1 off={off} len={len}");

            let (mut a, mut b) = (backing.clone(), backing.clone());
            prefix_sum_stride3(&mut a[off..off + len * 3], Some(tok));
            prefix_sum_scalar(&mut b[off..off + len * 3], 3);
            assert_eq!(a, b, "prefix3 off={off} len={len}");

            let (mut a, mut b) = (backing.clone(), backing.clone());
            prefix_sum_stride4(&mut a[off..off + len * 4], Some(tok));
            prefix_sum_scalar(&mut b[off..off + len * 4], 4);
            assert_eq!(a, b, "prefix4 off={off} len={len}");

            for sw in [
                SampleWidth::One,
                SampleWidth::Two,
                SampleWidth::Four,
                SampleWidth::Eight,
            ] {
                let bps = sw.bytes();
                for spp in [1usize, 3, 4] {
                    let r = off..off + len * bps * spp;
                    for bo in [ByteOrder::Little, ByteOrder::Big] {
                        let (mut a, mut b) = (backing.clone(), backing.clone());
                        decode_row_p2(&mut a[r.clone()], spp, sw, bo, Some(tok));
                        decode_row_p2(&mut b[r.clone()], spp, sw, bo, None);
                        assert_eq!(a, b, "p2 decode bps={bps} spp={spp} off={off} len={len}");
                        let (mut a, mut b) = (backing.clone(), backing.clone());
                        encode_row_p2(&mut a[r.clone()], spp, sw, bo, Some(tok));
                        encode_row_p2(&mut b[r.clone()], spp, sw, bo, None);
                        assert_eq!(a, b, "p2 encode bps={bps} spp={spp} off={off} len={len}");
                    }
                }
            }

            let src = &backing[off..off + len * 4];
            let mut simd = vec![vec![0u8; len]; 4];
            let mut scalar = vec![vec![0u8; len]; 4];
            for (planes, flag) in [(&mut simd, Some(tok)), (&mut scalar, None)] {
                let mut it = planes.iter_mut().map(|v| v.as_mut_slice());
                let out: [&mut [u8]; 4] = std::array::from_fn(|_| it.next().unwrap());
                shuffle4_msb_first(src, out, flag);
            }
            assert_eq!(simd, scalar, "shuffle4 off={off} len={len}");

            let planes: [&[u8]; 4] =
                std::array::from_fn(|k| &backing[off + k * len..off + (k + 1) * len]);
            let (mut a, mut b) = (vec![0f32; len], vec![0f32; len]);
            unshuffle_row_f32_stride1(planes, &mut a, Some(tok));
            unshuffle_row_f32_stride1(planes, &mut b, None);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a), bits(&b), "unshuffle1 off={off} len={len}");

            let w = len / 3;
            let planes3: [&[u8]; 4] =
                std::array::from_fn(|k| &backing[off + k * w * 3..off + (k + 1) * w * 3]);
            let mut s = [vec![0f32; w], vec![0f32; w], vec![0f32; w]];
            let mut c = [vec![0f32; w], vec![0f32; w], vec![0f32; w]];
            for (out, flag) in [(&mut s, Some(tok)), (&mut c, None)] {
                let [o0, o1, o2] = out;
                unshuffle_row_f32_stride3(planes3, [o0, o1, o2], flag);
            }
            for band in 0..3 {
                assert_eq!(
                    bits(&s[band]),
                    bits(&c[band]),
                    "unshuffle3 off={off} len={len}"
                );
            }

            // f32 stride-4 on misaligned planes with untouched guard margins
            let w4 = len / 4;
            let planes4: [&[u8]; 4] =
                std::array::from_fn(|k| &backing[off + k * w4 * 4..off + (k + 1) * w4 * 4]);
            const F32_GUARD: u32 = 0xDEAD_BEEF;
            let mut s4 = [
                vec![f32::from_bits(F32_GUARD); 3 + w4 + 3],
                vec![f32::from_bits(F32_GUARD); 3 + w4 + 3],
                vec![f32::from_bits(F32_GUARD); 3 + w4 + 3],
                vec![f32::from_bits(F32_GUARD); 3 + w4 + 3],
            ];
            let mut c4 = [
                vec![0f32; w4],
                vec![0f32; w4],
                vec![0f32; w4],
                vec![0f32; w4],
            ];
            {
                let [o0, o1, o2, o3] = &mut s4;
                unshuffle_row_f32_stride4(
                    planes4,
                    [
                        &mut o0[3..3 + w4],
                        &mut o1[3..3 + w4],
                        &mut o2[3..3 + w4],
                        &mut o3[3..3 + w4],
                    ],
                    Some(tok),
                );
                let [c0, c1, c2, c3] = &mut c4;
                unshuffle_row_f32_stride4(planes4, [c0, c1, c2, c3], None);
            }
            for band in 0..4 {
                assert_eq!(
                    bits(&s4[band][3..3 + w4]),
                    bits(&c4[band]),
                    "unshuffle4 off={off} len={len}"
                );
                assert!(s4[band][..3].iter().all(|v| v.to_bits() == F32_GUARD));
                assert!(s4[band][3 + w4..].iter().all(|v| v.to_bits() == F32_GUARD));
            }

            // u16 (f16) stride-1 unshuffle + shuffle2 on misaligned subslices with guard margins
            const U8_GUARD: u8 = 0x5A;
            const U16_GUARD: u16 = 0xBEEF;
            let planes2: [&[u8]; 2] =
                [&backing[off..off + len], &backing[off + len..off + 2 * len]];
            let mut u16_simd = vec![U16_GUARD; 3 + len + 3];
            let mut u16_scalar = vec![0u16; len];
            unshuffle_row_u16_stride1(planes2, &mut u16_simd[3..3 + len], Some(tok));
            unshuffle_row_u16_stride1(planes2, &mut u16_scalar, None);
            assert_eq!(
                &u16_simd[3..3 + len],
                &u16_scalar[..],
                "unshuffle_u16 off={off} len={len}"
            );
            assert!(u16_simd[..3].iter().all(|&v| v == U16_GUARD));
            assert!(u16_simd[3 + len..].iter().all(|&v| v == U16_GUARD));

            let src2 = &backing[off..off + len * 2];
            let (mut s2a, mut s2b) = (vec![U8_GUARD; 3 + len + 3], vec![U8_GUARD; 3 + len + 3]);
            let (mut c2a, mut c2b) = (vec![0u8; len], vec![0u8; len]);
            shuffle2_msb_first(
                src2,
                [&mut s2a[3..3 + len], &mut s2b[3..3 + len]],
                Some(tok),
            );
            shuffle2_msb_first(src2, [&mut c2a, &mut c2b], None);
            assert_eq!(&s2a[3..3 + len], &c2a[..], "shuffle2 a off={off} len={len}");
            assert_eq!(&s2b[3..3 + len], &c2b[..], "shuffle2 b off={off} len={len}");
            assert!(s2a[..3].iter().all(|&b| b == U8_GUARD));
            assert!(s2a[3 + len..].iter().all(|&b| b == U8_GUARD));
            assert!(s2b[..3].iter().all(|&b| b == U8_GUARD));
            assert!(s2b[3 + len..].iter().all(|&b| b == U8_GUARD));

            // f64 stride-1 unshuffle + shuffle8 on misaligned subslices with guard margins
            const F64_GUARD: u64 = 0xDEAD_BEEF_CAFE_BABE;
            let planes8: [&[u8]; 8] =
                std::array::from_fn(|k| &backing[off + k * len..off + (k + 1) * len]);
            let mut f64_simd = vec![f64::from_bits(F64_GUARD); 3 + len + 3];
            let mut f64_scalar = vec![0f64; len];
            unshuffle_row_f64_stride1(planes8, &mut f64_simd[3..3 + len], Some(tok));
            unshuffle_row_f64_stride1(planes8, &mut f64_scalar, None);
            let bits64 = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits64(&f64_simd[3..3 + len]),
                bits64(&f64_scalar),
                "unshuffle_f64 off={off} len={len}"
            );
            assert!(f64_simd[..3].iter().all(|v| v.to_bits() == F64_GUARD));
            assert!(f64_simd[3 + len..].iter().all(|v| v.to_bits() == F64_GUARD));

            let src8 = &backing[off..off + len * 8];
            let mut s8 = vec![vec![U8_GUARD; 3 + len + 3]; 8];
            let mut c8 = vec![vec![0u8; len]; 8];
            {
                let mut it = s8.iter_mut().map(|v| &mut v[3..3 + len]);
                let out: [&mut [u8]; 8] = std::array::from_fn(|_| it.next().unwrap());
                shuffle8_msb_first(src8, out, Some(tok));
                let mut itc = c8.iter_mut().map(|v| v.as_mut_slice());
                let outc: [&mut [u8]; 8] = std::array::from_fn(|_| itc.next().unwrap());
                shuffle8_msb_first(src8, outc, None);
            }
            for k in 0..8 {
                assert_eq!(
                    &s8[k][3..3 + len],
                    &c8[k][..],
                    "shuffle8 plane={k} off={off} len={len}"
                );
                assert!(s8[k][..3].iter().all(|&b| b == U8_GUARD));
                assert!(s8[k][3 + len..].iter().all(|&b| b == U8_GUARD));
            }

            let src = &backing[off..off + len];
            let (mut a, mut b) = (vec![0u8; len], vec![0u8; len]);
            diff_bytes_from(src, &mut a, 3, Some(tok));
            for i in 0..len {
                b[i] = if i < 3 {
                    src[i]
                } else {
                    src[i].wrapping_sub(src[i - 3])
                };
            }
            assert_eq!(a, b, "diff_bytes_from off={off} len={len}");
        }
    }
}

#[test]
fn prefix_sum_stride4_simd_matches_scalar_exhaustive_tails_and_wrapping() {
    let Some(tok) = SimdToken::detect() else {
        return;
    };
    for len in (0..=68).chain([127, 128, 129, 255, 256, 257]) {
        for p in 0..4u8 {
            let input = pattern(len, p);
            let (mut expected, mut got) = (input.clone(), input);
            prefix_sum_scalar(&mut expected, 4);
            prefix_sum_stride4(&mut got, Some(tok));
            assert_eq!(got, expected, "stride4 len={len} pattern={p}");
        }
    }
}

#[test]
fn unshuffle_f32_stride4_u16_f64_and_shuffle2_8_simd_match_scalar() {
    let Some(tok) = SimdToken::detect() else {
        return;
    };
    for &w in &[
        0usize, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65,
    ] {
        // f32 stride-4
        let raw4 = bytes(w * 4 * 4, (w * 17 + 1) as u64);
        let spr4 = w * 4;
        let planes4 = [
            &raw4[..spr4],
            &raw4[spr4..2 * spr4],
            &raw4[2 * spr4..3 * spr4],
            &raw4[3 * spr4..4 * spr4],
        ];
        let mut s = [vec![0f32; w], vec![0f32; w], vec![0f32; w], vec![0f32; w]];
        let mut c = [vec![0f32; w], vec![0f32; w], vec![0f32; w], vec![0f32; w]];
        for (out, flag) in [(&mut s, Some(tok)), (&mut c, None)] {
            let [o0, o1, o2, o3] = out;
            unshuffle_row_f32_stride4(planes4, [o0, o1, o2, o3], flag);
        }
        for band in 0..4 {
            let sb: Vec<u32> = s[band].iter().map(|v| v.to_bits()).collect();
            let cb: Vec<u32> = c[band].iter().map(|v| v.to_bits()).collect();
            assert_eq!(sb, cb, "unshuffle_f32_stride4 w={w} band={band}");
        }

        // u16 stride-1 unshuffle & shuffle2
        let raw2 = bytes(w * 2, (w * 23 + 2) as u64);
        let planes2 = [&raw2[..w], &raw2[w..2 * w]];
        let (mut u_simd, mut u_scalar) = (vec![0u16; w], vec![0u16; w]);
        unshuffle_row_u16_stride1(planes2, &mut u_simd, Some(tok));
        unshuffle_row_u16_stride1(planes2, &mut u_scalar, None);
        assert_eq!(u_simd, u_scalar, "unshuffle_u16 w={w}");

        let (mut s2_a, mut s2_b) = (vec![0u8; w], vec![0u8; w]);
        let (mut c2_a, mut c2_b) = (vec![0u8; w], vec![0u8; w]);
        shuffle2_msb_first(&raw2, [&mut s2_a, &mut s2_b], Some(tok));
        shuffle2_msb_first(&raw2, [&mut c2_a, &mut c2_b], None);
        assert_eq!((s2_a, s2_b), (c2_a, c2_b), "shuffle2 w={w}");

        // f64 stride-1 unshuffle & shuffle8
        let raw8 = bytes(w * 8, (w * 29 + 3) as u64);
        let planes8: [&[u8]; 8] = std::array::from_fn(|k| &raw8[k * w..(k + 1) * w]);
        let (mut f_simd, mut f_scalar) = (vec![0f64; w], vec![0f64; w]);
        unshuffle_row_f64_stride1(planes8, &mut f_simd, Some(tok));
        unshuffle_row_f64_stride1(planes8, &mut f_scalar, None);
        let fb_simd: Vec<u64> = f_simd.iter().map(|v| v.to_bits()).collect();
        let fb_scalar: Vec<u64> = f_scalar.iter().map(|v| v.to_bits()).collect();
        assert_eq!(fb_simd, fb_scalar, "unshuffle_f64 w={w}");

        let mut s8 = vec![vec![0u8; w]; 8];
        let mut c8 = vec![vec![0u8; w]; 8];
        for (planes, flag) in [(&mut s8, Some(tok)), (&mut c8, None)] {
            let mut it = planes.iter_mut().map(|v| v.as_mut_slice());
            let out: [&mut [u8]; 8] = std::array::from_fn(|_| it.next().unwrap());
            shuffle8_msb_first(&raw8, out, flag);
        }
        assert_eq!(s8, c8, "shuffle8 w={w}");
    }
}

fn check_words_parity<T: Word<B>, const B: usize>() {
    for stride in 1usize..=6 {
        for words in [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 16, 17, 31, 33, 100, 257,
        ] {
            // Extra trailing bytes (not a whole word) must be left untouched.
            for extra in [0usize, B - 1] {
                for p in 0..4u8 {
                    for bo in [ByteOrder::Little, ByteOrder::Big] {
                        let orig = pattern(words * B + extra, p);
                        let mut fast = orig.clone();
                        let mut reference = orig.clone();
                        prefix_sum_words::<T, B>(&mut fast, stride, bo);
                        prefix_sum_words_generic::<T, B>(&mut reference, stride, bo);
                        assert_eq!(
                            fast, reference,
                            "B={B} stride={stride} words={words} extra={extra} p={p} bo={bo:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn prefix_sum_words_const_stride_matches_reference_u16() {
    check_words_parity::<u16, 2>();
}

#[test]
fn prefix_sum_words_const_stride_matches_reference_u32() {
    check_words_parity::<u32, 4>();
}

#[test]
fn prefix_sum_words_const_stride_matches_reference_u64() {
    check_words_parity::<u64, 8>();
}
