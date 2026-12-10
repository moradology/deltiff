use super::{bytes, offsets, thin};
use crate::predictor2::{decode_in_place, encode_in_place};
use crate::{ByteOrder, Error, TileLayout};

const ORDERS: [ByteOrder; 2] = [ByteOrder::Little, ByteOrder::Big];

/// Independent reference: difference each channel using `u128` wrapping arithmetic.
fn ref_encode(buf: &[u8], l: TileLayout, bps: usize, bo: ByteOrder) -> Vec<u8> {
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
    let row = l.width * l.samples_per_pixel * bps;
    for y in 0..l.height {
        for i in l.samples_per_pixel..l.width * l.samples_per_pixel {
            let cur = load(&buf[y * row + i * bps..][..bps]);
            let prev = load(&buf[y * row + (i - l.samples_per_pixel) * bps..][..bps]);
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
    let l = TileLayout::new(4, 1, 1);
    let mut b = [1u8, 1, 1, 1];
    decode_in_place(&mut b, l, 1, ByteOrder::Little).unwrap();
    assert_eq!(b, [1, 2, 3, 4]);

    // Big-endian u16 deltas 0x00FF, +0x0001, +0xFFFF (== -1), +0 -> 0x00FF, 0x0100, 0x00FF, 0x00FF
    let mut b = [0x00, 0xFF, 0x00, 0x01, 0xFF, 0xFF, 0x00, 0x00];
    decode_in_place(&mut b, TileLayout::new(4, 1, 1), 2, ByteOrder::Big).unwrap();
    assert_eq!(b, [0x00, 0xFF, 0x01, 0x00, 0x00, 0xFF, 0x00, 0xFF]);

    // Two RGB pixels, wrapping: (250,0,10) then (+10,+1,+250) -> (4,1,4)
    let mut b = [250u8, 0, 10, 10, 1, 250];
    decode_in_place(&mut b, TileLayout::new(2, 1, 3), 1, ByteOrder::Little).unwrap();
    assert_eq!(b, [250, 0, 10, 4, 1, 4]);

    // Rows are independent.
    let mut b = [5u8, 1, 5, 1];
    decode_in_place(&mut b, TileLayout::new(2, 2, 1), 1, ByteOrder::Little).unwrap();
    assert_eq!(b, [5, 6, 5, 6]);
}

#[test]
#[cfg_attr(miri, ignore = "exhaustive sweep; too slow under Miri")]
fn encode_matches_reference_and_decode_roundtrips_bit_exact() {
    for bps in [1usize, 2, 4, 8] {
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
                    let l = TileLayout::new(w, h, spp);
                    let orig = bytes(w * h * spp * bps, (w * 97 + spp * 13 + bps) as u64);
                    let mut buf = orig.clone();
                    encode_in_place(&mut buf, l, bps, bo).unwrap();
                    assert_eq!(
                        buf,
                        ref_encode(&orig, l, bps, bo),
                        "encode bps={bps} spp={spp} {bo:?} {w}x{h}"
                    );
                    decode_in_place(&mut buf, l, bps, bo).unwrap();
                    assert_eq!(buf, orig, "roundtrip bps={bps} spp={spp} {bo:?} {w}x{h}");
                }
            }
        }
    }
}

#[test]
fn big_endian_equals_little_endian_with_byte_swapped_samples() {
    for bps in [2usize, 4, 8] {
        let l = TileLayout::new(37, 3, 1);
        let le = bytes(37 * 3 * bps, bps as u64);
        let be: Vec<u8> = le
            .chunks_exact(bps)
            .flat_map(|c| c.iter().rev().copied())
            .collect();
        let (mut a, mut b) = (le.clone(), be.clone());
        decode_in_place(&mut a, l, bps, ByteOrder::Little).unwrap();
        decode_in_place(&mut b, l, bps, ByteOrder::Big).unwrap();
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
    for bps in [1usize, 2, 4, 8] {
        for spp in [1usize, 3] {
            let l = TileLayout::new(1031, 5, spp);
            let orig = bytes(1031 * 5 * spp * bps, 99);
            let mut buf = orig.clone();
            encode_in_place(&mut buf, l, bps, ByteOrder::Little).unwrap();
            decode_in_place(&mut buf, l, bps, ByteOrder::Little).unwrap();
            assert_eq!(buf, orig, "bps={bps} spp={spp}");
        }
    }
}

#[test]
fn oversized_buffer_leaves_trailing_bytes_untouched() {
    let l = TileLayout::new(3, 1, 1);
    let mut buf = [1u8, 1, 1, 0xAA, 0xBB];
    decode_in_place(&mut buf, l, 1, ByteOrder::Little).unwrap();
    assert_eq!(buf, [1, 2, 3, 0xAA, 0xBB]);
    encode_in_place(&mut buf, l, 1, ByteOrder::Little).unwrap();
    assert_eq!(buf, [1, 1, 1, 0xAA, 0xBB]);
}

#[test]
fn zero_dimensions_are_noops_and_errors_are_reported() {
    let mut empty: [u8; 0] = [];
    for l in [TileLayout::new(0, 5, 1), TileLayout::new(5, 0, 3)] {
        decode_in_place(&mut empty, l, 4, ByteOrder::Little).unwrap();
        encode_in_place(&mut empty, l, 4, ByteOrder::Little).unwrap();
    }

    let mut buf = [0u8; 8];
    let l = TileLayout::new(4, 1, 1);
    for bps in [0usize, 3, 5, 6, 7, 9, 16] {
        assert_eq!(
            decode_in_place(&mut buf, l, bps, ByteOrder::Little),
            Err(Error::UnsupportedSampleWidth(bps))
        );
        assert_eq!(
            encode_in_place(&mut buf, l, bps, ByteOrder::Little),
            Err(Error::UnsupportedSampleWidth(bps))
        );
    }
    assert_eq!(
        decode_in_place(&mut buf, TileLayout::new(4, 1, 0), 1, ByteOrder::Little),
        Err(Error::InvalidSamplesPerPixel)
    );
    assert_eq!(
        decode_in_place(&mut buf, TileLayout::new(4, 1, 3), 1, ByteOrder::Little),
        Err(Error::SizeMismatch {
            expected: 12,
            got: 8
        })
    );
}

#[test]
fn hostile_short_and_overflowing_layouts_return_err_without_panicking() {
    for bps in [1usize, 2, 4, 8] {
        for spp in [1usize, 3, 4] {
            for (w, h) in [(1usize, 1usize), (7, 3), (17, 2), (64, 4)] {
                let need = w * h * spp * bps;
                for len in [0, 1, need / 2, need - 1].into_iter().filter(|&n| n < need) {
                    let mut buf = vec![0u8; len];
                    let l = TileLayout::new(w, h, spp);
                    assert!(matches!(
                        decode_in_place(&mut buf, l, bps, ByteOrder::Little),
                        Err(Error::SizeMismatch { .. })
                    ));
                    assert!(matches!(
                        encode_in_place(&mut buf, l, bps, ByteOrder::Big),
                        Err(Error::SizeMismatch { .. })
                    ));
                }
            }
        }
    }
    let mut buf = [0u8; 16];
    for l in [
        TileLayout::new(usize::MAX, 2, 1),
        TileLayout::new(usize::MAX / 2, 1, 3),
        TileLayout::new(usize::MAX / 4 + 1, 1, 1),
        TileLayout::new(usize::MAX / 3, usize::MAX / 3, 4),
    ] {
        assert_eq!(
            decode_in_place(&mut buf, l, 4, ByteOrder::Little),
            Err(Error::SizeMismatch {
                expected: usize::MAX,
                got: 0
            }),
            "{l:?}"
        );
    }
}

#[test]
fn layout_helpers_report_sizes_and_overflow() {
    let l = TileLayout::new(4, 3, 2);
    assert_eq!(l.sample_count(), Some(24));
    assert_eq!(l.byte_len(4), Some(96));
    assert_eq!(TileLayout::new(usize::MAX, 2, 1).sample_count(), None);
    assert_eq!(TileLayout::new(usize::MAX, 1, 1).byte_len(2), None);
}

#[test]
fn layout_helpers_reject_zero_samples_per_pixel_like_dims() {
    let l = TileLayout::new(4, 3, 0);
    assert_eq!(l.sample_count(), None);
    assert_eq!(l.byte_len(4), None);
    let mut out = [0u8; 12];
    assert_eq!(
        decode_in_place(&mut out, l, 1, ByteOrder::Little),
        Err(Error::InvalidSamplesPerPixel)
    );
}

/// Issue #1: P2 on byte subslices starting at offsets 0..32 must match the reference (the NEON
/// and AVX2 paths reinterpret byte offsets as typed lanes) and leave surrounding bytes alone.
#[test]
fn misaligned_subslices_match_reference_and_leave_margins_untouched() {
    const PAD: u8 = 0x3B;
    for bps in [1usize, 2, 4, 8] {
        for spp in [1usize, 3, 4] {
            for w in thin(&[1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49], 4) {
                for bo in ORDERS {
                    let l = TileLayout::new(w, 2, spp);
                    let len = w * 2 * spp * bps;
                    let orig = bytes(len, (w * 97 + spp * 13 + bps) as u64);
                    let want = ref_encode(&orig, l, bps, bo);
                    for off in offsets() {
                        let mut backing = vec![PAD; off + len + 11];
                        backing[off..off + len].copy_from_slice(&orig);
                        encode_in_place(&mut backing[off..off + len + 11], l, bps, bo).unwrap();
                        assert_eq!(
                            &backing[off..off + len],
                            &want[..],
                            "encode bps={bps} spp={spp} w={w} {bo:?} off={off}"
                        );
                        decode_in_place(&mut backing[off..off + len], l, bps, bo).unwrap();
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

/// Issue #1: absurd layouts paired with tiny buffers must be rejected, never processed.
#[test]
fn extreme_dimensions_with_tiny_buffers_are_rejected() {
    let mut buf = [0u8; 64];
    for l in [
        TileLayout::new(usize::MAX / 16, 1, 1),
        TileLayout::new(1, usize::MAX / 16, 1),
        TileLayout::new(usize::MAX, 1, 1),
        TileLayout::new(usize::MAX / 3, 2, 2),
    ] {
        for bps in [1usize, 2, 4, 8] {
            assert!(matches!(
                decode_in_place(&mut buf, l, bps, ByteOrder::Little),
                Err(Error::SizeMismatch { .. })
            ));
            assert!(encode_in_place(&mut buf, l, bps, ByteOrder::Big).is_err());
        }
    }
    assert_eq!(buf, [0u8; 64]);
}
