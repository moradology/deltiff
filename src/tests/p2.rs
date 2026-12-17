use super::{bytes, offsets, thin};
use crate::Predictor2;
use crate::{BufferRole, ByteOrder, Error, FloatWidth, Layout, SampleWidth, TileDims};

const ORDERS: [ByteOrder; 2] = [ByteOrder::Little, ByteOrder::Big];
const WIDTHS: [SampleWidth; 4] = [
    SampleWidth::One,
    SampleWidth::Two,
    SampleWidth::Four,
    SampleWidth::Eight,
];

fn lay(w: usize, h: usize, spp: usize) -> Layout {
    Layout::new(w, h, spp).unwrap()
}

/// Independent reference: difference each channel using `u128` wrapping arithmetic.
fn ref_encode(buf: &[u8], l: Layout, sw: SampleWidth, bo: ByteOrder) -> Vec<u8> {
    let bps = sw.bytes();
    let (width, height, spp) = (l.width(), l.height(), l.samples_per_pixel());
    let load = |c: &[u8]| -> u128 {
        let mut v = 0u128;
        match bo {
            ByteOrder::Little => c.iter().rev().for_each(|&b| v = (v << 8) | u128::from(b)),
            ByteOrder::Big => c.iter().for_each(|&b| v = (v << 8) | u128::from(b)),
        }
        v
    };
    let store = |mut v: u128, out: &mut [u8]| {
        let n = out.len();
        for i in 0..n {
            let byte = (v & 0xFF) as u8;
            v >>= 8;
            match bo {
                ByteOrder::Little => out[i] = byte,
                ByteOrder::Big => out[n - 1 - i] = byte,
            }
        }
    };
    let mask = if bps == 16 {
        u128::MAX
    } else {
        (1u128 << (8 * bps)) - 1
    };
    let mut out = buf.to_vec();
    let row = width * spp * bps;
    for y in 0..height {
        for i in spp..width * spp {
            let cur = load(&buf[y * row + i * bps..][..bps]);
            let prev = load(&buf[y * row + (i - spp) * bps..][..bps]);
            store(
                cur.wrapping_sub(prev) & mask,
                &mut out[y * row + i * bps..][..bps],
            );
        }
    }
    out
}

#[test]
fn known_answer_vectors() {
    let l = lay(4, 1, 1);
    let mut b = [1u8, 1, 1, 1];
    Predictor2::new(l, SampleWidth::One, ByteOrder::Little)
        .decode_in_place(&mut b)
        .unwrap();
    assert_eq!(b, [1, 2, 3, 4]);

    // Big-endian u16 deltas 0x00FF, +0x0001, +0xFFFF (== -1), +0 -> 0x00FF, 0x0100, 0x00FF, 0x00FF
    let mut b = [0x00, 0xFF, 0x00, 0x01, 0xFF, 0xFF, 0x00, 0x00];
    Predictor2::new(lay(4, 1, 1), SampleWidth::Two, ByteOrder::Big)
        .decode_in_place(&mut b)
        .unwrap();
    assert_eq!(b, [0x00, 0xFF, 0x01, 0x00, 0x00, 0xFF, 0x00, 0xFF]);

    // Two RGB pixels, wrapping: (250,0,10) then (+10,+1,+250) -> (4,1,4)
    let mut b = [250u8, 0, 10, 10, 1, 250];
    Predictor2::new(lay(2, 1, 3), SampleWidth::One, ByteOrder::Little)
        .decode_in_place(&mut b)
        .unwrap();
    assert_eq!(b, [250, 0, 10, 4, 1, 4]);

    // Rows are independent.
    let mut b = [5u8, 1, 5, 1];
    Predictor2::new(lay(2, 2, 1), SampleWidth::One, ByteOrder::Little)
        .decode_in_place(&mut b)
        .unwrap();
    assert_eq!(b, [5, 6, 5, 6]);
}

#[test]
#[cfg_attr(miri, ignore = "exhaustive sweep; too slow under Miri")]
fn encode_matches_reference_and_decode_roundtrips_bit_exact() {
    for sw in WIDTHS {
        let bps = sw.bytes();
        for spp in [1usize, 2, 3, 4, 5, 7] {
            for bo in ORDERS {
                for (w, h) in [
                    (1, 1),
                    (2, 1),
                    (3, 2),
                    (7, 3),
                    (16, 2),
                    (17, 2),
                    (33, 3),
                    (65, 2),
                ] {
                    let l = lay(w, h, spp);
                    let orig = bytes(w * h * spp * bps, (w * 97 + spp * 13 + bps) as u64);
                    let mut buf = orig.clone();
                    Predictor2::new(l, sw, bo)
                        .encode_in_place(&mut buf)
                        .unwrap();
                    assert_eq!(
                        buf,
                        ref_encode(&orig, l, sw, bo),
                        "encode bps={bps} spp={spp} {bo:?} {w}x{h}"
                    );
                    Predictor2::new(l, sw, bo)
                        .decode_in_place(&mut buf)
                        .unwrap();
                    assert_eq!(buf, orig, "roundtrip bps={bps} spp={spp} {bo:?} {w}x{h}");
                }
            }
        }
    }
}

#[test]
fn big_endian_equals_little_endian_with_byte_swapped_samples() {
    for sw in &WIDTHS[1..] {
        let (sw, bps) = (*sw, sw.bytes());
        let l = lay(37, 3, 1);
        let le = bytes(37 * 3 * bps, bps as u64);
        let be: Vec<u8> = le
            .chunks_exact(bps)
            .flat_map(|c| c.iter().rev().copied())
            .collect();
        let (mut a, mut b) = (le.clone(), be.clone());
        Predictor2::new(l, sw, ByteOrder::Little)
            .decode_in_place(&mut a)
            .unwrap();
        Predictor2::new(l, sw, ByteOrder::Big)
            .decode_in_place(&mut b)
            .unwrap();
        let a_swapped: Vec<u8> = a
            .chunks_exact(bps)
            .flat_map(|c| c.iter().rev().copied())
            .collect();
        assert_eq!(a_swapped, b, "bps={bps}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "exhaustive sweep; too slow under Miri")]
fn large_tiles_exercise_long_vector_loops() {
    for sw in WIDTHS {
        let bps = sw.bytes();
        for spp in [1usize, 3] {
            let l = lay(1031, 5, spp);
            let orig = bytes(1031 * 5 * spp * bps, 99);
            let mut buf = orig.clone();
            Predictor2::new(l, sw, ByteOrder::Little)
                .encode_in_place(&mut buf)
                .unwrap();
            Predictor2::new(l, sw, ByteOrder::Little)
                .decode_in_place(&mut buf)
                .unwrap();
            assert_eq!(buf, orig, "bps={bps} spp={spp}");
        }
    }
}

#[test]
fn oversized_buffer_leaves_trailing_bytes_untouched() {
    let l = lay(3, 1, 1);
    let mut buf = [1u8, 1, 1, 0xAA, 0xBB];
    Predictor2::new(l, SampleWidth::One, ByteOrder::Little)
        .decode_in_place(&mut buf)
        .unwrap();
    assert_eq!(buf, [1, 2, 3, 0xAA, 0xBB]);
    Predictor2::new(l, SampleWidth::One, ByteOrder::Little)
        .encode_in_place(&mut buf)
        .unwrap();
    assert_eq!(buf, [1, 1, 1, 0xAA, 0xBB]);
}

#[test]
fn zero_dimensions_are_noops_and_short_buffers_are_reported() {
    let mut empty: [u8; 0] = [];
    for l in [lay(0, 5, 1), lay(5, 0, 3), lay(usize::MAX / 16, 0, 1)] {
        for sw in WIDTHS {
            Predictor2::new(l, sw, ByteOrder::Little)
                .decode_in_place(&mut empty)
                .unwrap();
            Predictor2::new(l, sw, ByteOrder::Little)
                .encode_in_place(&mut empty)
                .unwrap();
        }
    }

    let mut buf = [0u8; 8];
    assert_eq!(
        Predictor2::new(lay(4, 1, 3), SampleWidth::One, ByteOrder::Little)
            .decode_in_place(&mut buf),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::InPlace,
            needed: 12,
            got: 8,
        })
    );
    assert_eq!(
        Predictor2::new(lay(4, 1, 1), SampleWidth::Four, ByteOrder::Big).encode_in_place(&mut buf),
        Err(Error::BufferTooSmall {
            buffer: BufferRole::InPlace,
            needed: 16,
            got: 8,
        })
    );
}

#[test]
fn hostile_short_buffers_return_err_without_panicking_or_writing() {
    for sw in WIDTHS {
        let bps = sw.bytes();
        for spp in [1usize, 3, 4] {
            for (w, h) in [(1usize, 1usize), (7, 3), (17, 2), (64, 4)] {
                let need = w * h * spp * bps;
                for len in [0, 1, need / 2, need - 1].into_iter().filter(|&n| n < need) {
                    let mut buf = bytes(len, len as u64);
                    let keep = buf.clone();
                    let l = lay(w, h, spp);
                    let err = Err(Error::BufferTooSmall {
                        buffer: BufferRole::InPlace,
                        needed: need,
                        got: len,
                    });
                    assert_eq!(
                        Predictor2::new(l, sw, ByteOrder::Little).decode_in_place(&mut buf),
                        err
                    );
                    assert_eq!(
                        Predictor2::new(l, sw, ByteOrder::Big).encode_in_place(&mut buf),
                        err
                    );
                    assert_eq!(buf, keep);
                }
            }
        }
    }
}

#[test]
fn layout_rejects_zero_samples_per_pixel_and_overflow() {
    assert_eq!(Layout::new(4, 3, 0), Err(Error::ZeroSamplesPerPixel));
    assert_eq!(Layout::new(0, 0, 0), Err(Error::ZeroSamplesPerPixel));
    for (w, h, spp) in [
        (usize::MAX, 2, 1),
        (usize::MAX / 2, 1, 3),
        (usize::MAX / 16 + 1, 1, 1),
        (usize::MAX / 3, usize::MAX / 3, 4),
        // Zero height still requires one scanline to be representable.
        (usize::MAX / 8, 0, 1),
        (1, usize::MAX / 16 + 1, 1),
    ] {
        assert_eq!(
            Layout::new(w, h, spp),
            Err(Error::LayoutOverflow),
            "{w}x{h}x{spp}"
        );
    }
    // The largest representable shapes are accepted, and their sizes do not overflow.
    let l = lay(usize::MAX / 16, 1, 1);
    assert_eq!(l.byte_len(SampleWidth::Sixteen), usize::MAX / 16 * 16);
    assert_eq!(l.float_byte_len(FloatWidth::CF64), usize::MAX / 16 * 16);
    let l = lay(0, usize::MAX, 7);
    assert_eq!(l.byte_len(SampleWidth::Sixteen), 0);
    assert_eq!(l.row_bytes(SampleWidth::Sixteen), 0);
}

#[test]
fn layout_accessors_report_sizes() {
    let l = lay(4, 3, 2);
    assert_eq!((l.width(), l.height(), l.samples_per_pixel()), (4, 3, 2));
    assert_eq!(l.sample_count(), 24);
    assert_eq!(l.row_bytes(SampleWidth::Two), 16);
    assert_eq!(l.byte_len(SampleWidth::Four), 96);
    assert_eq!(l.float_row_bytes(FloatWidth::F16), 16);
    assert_eq!(l.float_byte_len(FloatWidth::F32), 96);
    assert_eq!(l.float_byte_len(FloatWidth::F64), 192);
    assert_eq!(l.float_row_bytes(FloatWidth::CF64), 128);
    assert_eq!(l.float_byte_len(FloatWidth::CF64), 384);
    assert_eq!(lay(9, 0, 3).row_bytes(SampleWidth::Eight), 9 * 3 * 8);
    assert_eq!(lay(9, 0, 3).byte_len(SampleWidth::Eight), 0);
    assert_eq!(lay(9, 0, 3).float_row_bytes(FloatWidth::F64), 9 * 3 * 8);
    assert_eq!(lay(9, 0, 3).float_byte_len(FloatWidth::F64), 0);
    assert_eq!(lay(9, 0, 3).float_row_bytes(FloatWidth::CF64), 9 * 3 * 16);
    assert_eq!(lay(9, 0, 3).float_byte_len(FloatWidth::CF64), 0);
    assert_eq!(l.to_string(), "4x3x2");

    // Self-documenting constructors: Layout::planar and TileDims
    let planar = Layout::planar(16, 8).unwrap();
    assert_eq!(planar, Layout::new(16, 8, 1).unwrap());
    let dims = TileDims {
        width: 4,
        height: 3,
        samples_per_pixel: 2,
    };
    assert_eq!(Layout::from_dims(dims).unwrap(), l);
    assert_eq!(TileDims::from(l), dims);
    assert_eq!(
        Layout::from_dims(TileDims {
            width: 4,
            height: 3,
            samples_per_pixel: 0,
        }),
        Err(Error::ZeroSamplesPerPixel)
    );
}

#[test]
fn layout_size_accessors_are_const_evaluable() {
    const LAYOUT: Layout = match Layout::new(4, 3, 2) {
        Ok(l) => l,
        Err(_) => panic!("valid layout"),
    };
    const ROW_U16: usize = LAYOUT.row_bytes(SampleWidth::Two);
    const TILE_U32: usize = LAYOUT.byte_len(SampleWidth::Four);
    const ROW_F16: usize = LAYOUT.float_row_bytes(FloatWidth::F16);
    const TILE_F32: usize = LAYOUT.float_byte_len(FloatWidth::F32);
    const TILE_F64: usize = LAYOUT.float_byte_len(FloatWidth::F64);

    // Sizing fixed-size arrays at compile time requires `const fn`.
    let row_buf = [0u8; LAYOUT.row_bytes(SampleWidth::Two)];
    let tile_buf = [0u8; LAYOUT.byte_len(SampleWidth::Four)];
    let float_row_buf = [0u8; LAYOUT.float_row_bytes(FloatWidth::F16)];
    let float_tile_buf = [0u8; LAYOUT.float_byte_len(FloatWidth::F32)];

    assert_eq!(ROW_U16, 16);
    assert_eq!(TILE_U32, 96);
    assert_eq!(ROW_F16, 16);
    assert_eq!(TILE_F32, 96);
    assert_eq!(TILE_F64, 192);
    assert_eq!(row_buf.len(), 16);
    assert_eq!(tile_buf.len(), 96);
    assert_eq!(float_row_buf.len(), 16);
    assert_eq!(float_tile_buf.len(), 96);
}

#[test]
fn sample_width_conversions_and_standard_traits() {
    for n in 0..=20usize {
        let w = SampleWidth::from_bytes(n);
        assert_eq!(w.is_some(), matches!(n, 1 | 2 | 4 | 8 | 16), "n={n}");
        assert_eq!(
            SampleWidth::try_from(n),
            w.ok_or(Error::InvalidSampleWidth { got: n })
        );
        if let Some(w) = w {
            assert_eq!(w.bytes(), n);
        }
        let f = FloatWidth::from_bytes(n);
        assert_eq!(f.is_some(), matches!(n, 2 | 4 | 8 | 16), "n={n}");
        assert_eq!(
            FloatWidth::try_from(n),
            f.ok_or(Error::InvalidFloatWidth { got: n })
        );
        if let Some(f) = f {
            assert_eq!(f.bytes(), n);
            let sw = SampleWidth::from(f);
            assert_eq!(sw.bytes(), n);
            assert_eq!(FloatWidth::try_from(sw), Ok(f));
        }
    }
    assert_eq!(
        FloatWidth::try_from(SampleWidth::One),
        Err(Error::InvalidFloatWidth { got: 1 })
    );

    // Ordering
    assert!(SampleWidth::One < SampleWidth::Two);
    assert!(SampleWidth::Two < SampleWidth::Four);
    assert!(SampleWidth::Four < SampleWidth::Eight);
    assert!(SampleWidth::Eight < SampleWidth::Sixteen);
    assert!(FloatWidth::F16 < FloatWidth::F32);
    assert!(FloatWidth::F32 < FloatWidth::F64);
    assert!(FloatWidth::F64 < FloatWidth::CF64);

    // Display & ByteOrder::NATIVE
    assert_eq!(SampleWidth::One.to_string(), "1-byte");
    assert_eq!(SampleWidth::Two.to_string(), "2-byte");
    assert_eq!(SampleWidth::Four.to_string(), "4-byte");
    assert_eq!(SampleWidth::Eight.to_string(), "8-byte");
    assert_eq!(SampleWidth::Sixteen.to_string(), "16-byte");
    assert_eq!(FloatWidth::F16.to_string(), "f16");
    assert_eq!(FloatWidth::F32.to_string(), "f32");
    assert_eq!(FloatWidth::F64.to_string(), "f64");
    assert_eq!(FloatWidth::CF64.to_string(), "cf64");
    assert_eq!(ByteOrder::Little.to_string(), "little-endian");
    assert_eq!(ByteOrder::Big.to_string(), "big-endian");
    #[cfg(target_endian = "little")]
    assert_eq!(ByteOrder::NATIVE, ByteOrder::Little);
    #[cfg(target_endian = "big")]
    assert_eq!(ByteOrder::NATIVE, ByteOrder::Big);
}

#[test]
fn errors_display_their_condition_and_hash() {
    use std::collections::HashSet;

    let errs = [
        Error::BufferTooSmall {
            buffer: BufferRole::Input,
            needed: 12,
            got: 8,
        },
        Error::BufferTooSmall {
            buffer: BufferRole::Output,
            needed: 12,
            got: 8,
        },
        Error::BufferTooSmall {
            buffer: BufferRole::InPlace,
            needed: 12,
            got: 8,
        },
        Error::BufferTooSmall {
            buffer: BufferRole::Scratch,
            needed: 12,
            got: 8,
        },
        Error::LengthMismatch {
            expected: 6,
            got: 7,
        },
        Error::ZeroSamplesPerPixel,
        Error::LayoutOverflow,
        Error::ZeroElementSize,
        Error::InvalidSampleWidth { got: 3 },
        Error::InvalidFloatWidth { got: 1 },
        Error::UnsupportedSamplesPerPixel { got: 3 },
    ];
    let set: HashSet<Error> = errs.into_iter().collect();
    assert_eq!(set.len(), errs.len());

    assert_eq!(
        errs[0].to_string(),
        "input buffer too small: needed 12, got 8"
    );
    assert_eq!(
        errs[1].to_string(),
        "output buffer too small: needed 12, got 8"
    );
    assert_eq!(
        errs[2].to_string(),
        "in-place buffer too small: needed 12, got 8"
    );
    assert_eq!(
        errs[3].to_string(),
        "scratch buffer too small: needed 12, got 8"
    );
    assert_eq!(
        errs[4].to_string(),
        "buffer length mismatch: expected 6, got 7"
    );
    assert_eq!(errs[5].to_string(), "samples_per_pixel must be at least 1");
    assert_eq!(errs[6].to_string(), "layout size overflows usize");
    assert_eq!(errs[7].to_string(), "element size must be at least 1");
    assert_eq!(
        errs[8].to_string(),
        "invalid sample width: 3 bytes (expected 1, 2, 4, 8, or 16)"
    );
    assert_eq!(
        errs[9].to_string(),
        "invalid float width: 1 bytes (expected 2, 4, 8, or 16)"
    );
    assert_eq!(errs[10].to_string(), "unsupported samples_per_pixel: 3");
}

/// Issue #1: P2 on byte subslices starting at offsets 0..32 must match the reference (the NEON
/// and AVX2 paths reinterpret byte offsets as typed lanes) and leave surrounding bytes alone.
#[test]
fn misaligned_subslices_match_reference_and_leave_margins_untouched() {
    const PAD: u8 = 0x3B;
    for sw in WIDTHS {
        let bps = sw.bytes();
        for spp in [1usize, 3, 4] {
            for w in thin(&[1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49], 4) {
                for bo in ORDERS {
                    let l = lay(w, 2, spp);
                    let len = w * 2 * spp * bps;
                    let orig = bytes(len, (w * 97 + spp * 13 + bps) as u64);
                    let want = ref_encode(&orig, l, sw, bo);
                    for off in offsets() {
                        let mut backing = vec![PAD; off + len + 11];
                        backing[off..off + len].copy_from_slice(&orig);
                        Predictor2::new(l, sw, bo)
                            .encode_in_place(&mut backing[off..off + len + 11])
                            .unwrap();
                        assert_eq!(
                            &backing[off..off + len],
                            &want[..],
                            "encode bps={bps} spp={spp} w={w} {bo:?} off={off}"
                        );
                        Predictor2::new(l, sw, bo)
                            .decode_in_place(&mut backing[off..off + len])
                            .unwrap();
                        assert_eq!(
                            &backing[off..off + len],
                            &orig[..],
                            "decode bps={bps} spp={spp} w={w} {bo:?} off={off}"
                        );
                        assert!(backing[..off].iter().all(|&b| b == PAD));
                        assert!(backing[off + len..].iter().all(|&b| b == PAD));
                    }
                }
            }
        }
    }
}

/// Issue #1: absurd (but representable) layouts paired with tiny buffers must be rejected,
/// never processed.
#[test]
fn extreme_dimensions_with_tiny_buffers_are_rejected() {
    let mut buf = [0u8; 64];
    for l in [
        lay(usize::MAX / 32, 1, 1),
        lay(1, usize::MAX / 16, 1),
        lay(usize::MAX / 16, 1, 1),
        lay(usize::MAX / 64, 2, 2),
    ] {
        for sw in WIDTHS {
            assert_eq!(
                Predictor2::new(l, sw, ByteOrder::Little).decode_in_place(&mut buf),
                Err(Error::BufferTooSmall {
                    buffer: BufferRole::InPlace,
                    needed: l.byte_len(sw),
                    got: 64,
                })
            );
            assert!(
                Predictor2::new(l, sw, ByteOrder::Big)
                    .encode_in_place(&mut buf)
                    .is_err()
            );
        }
    }
    assert_eq!(buf, [0u8; 64]);
}

#[test]
fn row_wise_and_row_codec_match_whole_tile_bit_for_bit() {
    for sw in WIDTHS {
        let bps = sw.bytes();
        for spp in [1usize, 2, 3, 4, 5] {
            for bo in ORDERS {
                for &(w, h) in &[(0, 3), (1, 2), (7, 3), (16, 4), (33, 3), (64, 2)] {
                    let l = lay(w, h, spp);
                    let row_l = Layout::row(w, spp).unwrap();
                    assert_eq!(row_l.samples_per_row(), w * spp);
                    let len = l.byte_len(sw);
                    let orig = bytes(len, (w * 41 + h * 7 + spp * 3 + bps) as u64);

                    // Whole-tile reference
                    let mut tile_enc = orig.clone();
                    Predictor2::new(l, sw, bo)
                        .encode_in_place(&mut tile_enc)
                        .unwrap();

                    // Row-by-row via Predictor2
                    let codec = Predictor2::new(l, sw, bo);
                    assert_eq!(codec.row_bytes(), l.row_bytes(sw));
                    assert_eq!(codec.samples_per_pixel(), spp);
                    assert_eq!(codec.sample_width(), sw);
                    assert_eq!(codec.byte_order(), bo);

                    let mut row_enc = orig.clone();
                    if codec.row_bytes() > 0 {
                        for row in row_enc.chunks_exact_mut(codec.row_bytes()) {
                            codec.encode_row_in_place(row).unwrap();
                        }
                    } else {
                        codec.encode_row_in_place(&mut []).unwrap();
                    }
                    assert_eq!(
                        row_enc, tile_enc,
                        "p2 encode {sw:?} spp={spp} {bo:?} {w}x{h}"
                    );

                    // Decode row-by-row via Predictor2
                    let mut row_dec = tile_enc.clone();
                    if codec.row_bytes() > 0 {
                        for row in row_dec.chunks_exact_mut(codec.row_bytes()) {
                            codec.decode_row_in_place(row).unwrap();
                        }
                    } else {
                        codec.decode_row_in_place(&mut []).unwrap();
                    }
                    assert_eq!(row_dec, orig, "p2 decode {sw:?} spp={spp} {bo:?} {w}x{h}");

                    // Free-function row APIs (with oversized buffer trailing sentinel)
                    if h > 0 && codec.row_bytes() > 0 {
                        let rb = codec.row_bytes();
                        let mut one = vec![0xAAu8; rb + 7];
                        one[..rb].copy_from_slice(&orig[..rb]);
                        Predictor2::new(row_l, sw, bo)
                            .encode_row_in_place(&mut one)
                            .unwrap();
                        assert_eq!(&one[..rb], &tile_enc[..rb]);
                        assert!(one[rb..].iter().all(|&b| b == 0xAA));
                        Predictor2::new(row_l, sw, bo)
                            .decode_row_in_place(&mut one)
                            .unwrap();
                        assert_eq!(&one[..rb], &orig[..rb]);
                        assert!(one[rb..].iter().all(|&b| b == 0xAA));
                    }
                }
            }
        }
    }
}

#[test]
fn row_wise_rejects_short_buffers_without_mutating() {
    let l = Layout::new(8, 0, 3).unwrap(); // height=0 ignored by row functions
    let rb = l.row_bytes(SampleWidth::Two);
    let mut short = vec![0x5Au8; rb - 1];
    let err = Err(Error::BufferTooSmall {
        buffer: BufferRole::InPlace,
        needed: rb,
        got: rb - 1,
    });
    assert_eq!(
        Predictor2::new(l, SampleWidth::Two, ByteOrder::Little).decode_row_in_place(&mut short),
        err
    );
    assert_eq!(
        Predictor2::new(l, SampleWidth::Two, ByteOrder::Little).encode_row_in_place(&mut short),
        err
    );
    let codec = Predictor2::new(l, SampleWidth::Two, ByteOrder::Little);
    assert_eq!(codec.decode_row_in_place(&mut short), err);
    assert_eq!(codec.encode_row_in_place(&mut short), err);
    assert!(short.iter().all(|&b| b == 0x5A));
}

#[test]
fn row_wise_misaligned_subslices_leave_guard_margins_untouched() {
    const PAD: u8 = 0x6D;
    for sw in WIDTHS {
        let bps = sw.bytes();
        for spp in [1usize, 3, 4] {
            for w in thin(&[1usize, 7, 15, 16, 17, 32, 33, 48, 49], 3) {
                for bo in ORDERS {
                    let l = Layout::row(w, spp).unwrap();
                    let codec = Predictor2::new(l, sw, bo);
                    let rb = codec.row_bytes();
                    let orig = bytes(rb, (w * 53 + spp * 11 + bps) as u64);
                    let want = ref_encode(&orig, l, sw, bo);
                    for off in offsets() {
                        let mut backing = vec![PAD; off + rb + 9];
                        backing[off..off + rb].copy_from_slice(&orig);
                        codec.encode_row_in_place(&mut backing[off..]).unwrap();
                        assert_eq!(
                            &backing[off..off + rb],
                            &want[..],
                            "row encode bps={bps} spp={spp} w={w} {bo:?} off={off}"
                        );
                        codec.decode_row_in_place(&mut backing[off..]).unwrap();
                        assert_eq!(
                            &backing[off..off + rb],
                            &orig[..],
                            "row decode bps={bps} spp={spp} w={w} {bo:?} off={off}"
                        );
                        assert!(backing[..off].iter().all(|&b| b == PAD));
                        assert!(backing[off + rb..].iter().all(|&b| b == PAD));
                    }
                }
            }
        }
    }
}

#[test]
fn immutable_decode_resets_each_row_and_checks_lengths_before_writing() {
    let p = Predictor2::new(lay(2, 2, 3), SampleWidth::One, ByteOrder::Little);
    let src = [10, 20, 30, 1, 2, 3, 255, 4, 5, 1, 2, 3, 99];
    let mut dst = [77; 13];
    assert!(p.decode(&src[..11], &mut dst).is_err());
    assert!(p.decode(&src, &mut dst[..11]).is_err());
    assert!(p.decode_row(&src[..5], &mut dst).is_err());
    assert!(p.decode_row(&src, &mut dst[..5]).is_err());
    assert_eq!(dst, [77; 13]);
    p.decode_row(&src, &mut dst).unwrap();
    assert_eq!(dst, [10, 20, 30, 11, 22, 33, 77, 77, 77, 77, 77, 77, 77]);
    p.decode(&src, &mut dst).unwrap();
    assert_eq!(dst, [10, 20, 30, 11, 22, 33, 255, 4, 5, 0, 6, 8, 77]);
}
