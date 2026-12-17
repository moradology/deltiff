use super::{bytes, offsets, thin};
use crate::Error;
use crate::shuffle::{Codec, shuffle_bytes, shuffle_planes, unshuffle_bytes, unshuffle_planes};

/// Borrow `N` planes of a `Vec<Vec<u8>>` mutably.
fn planes_mut<const N: usize>(p: &mut [Vec<u8>]) -> [&mut [u8]; N] {
    let mut it = p.iter_mut().map(Vec::as_mut_slice);
    core::array::from_fn(|_| it.next().unwrap())
}

fn planes_ref<const N: usize>(p: &[Vec<u8>]) -> [&[u8]; N] {
    core::array::from_fn(|k| p[k].as_slice())
}

#[test]
fn unshuffle_planes_exact_for_vector_and_generic_widths() {
    fn check<const N: usize>(count: usize) {
        let p: Vec<Vec<u8>> = (0..N)
            .map(|k| {
                (0..count)
                    .map(|i| (i.wrapping_mul(2 * k + 3) + k + 1) as u8)
                    .collect()
            })
            .collect();
        let mut out = vec![0u8; count * N];
        unshuffle_planes(planes_ref::<N>(&p), &mut out).unwrap();
        for i in 0..count {
            let expect: Vec<u8> = (0..N).map(|k| p[k][i]).collect();
            assert_eq!(&out[i * N..(i + 1) * N], expect.as_slice(), "N={N} i={i}");
        }
    }
    for count in [0usize, 1, 15, 16, 17, 33, 64] {
        check::<1>(count);
        check::<2>(count);
        check::<3>(count);
        check::<4>(count);
        check::<8>(count);
        check::<16>(count);
    }
}

#[test]
fn shuffle_then_unshuffle_roundtrips_across_counts() {
    fn check<const N: usize>(count: usize) {
        let src = bytes(count * N, N as u64);
        let mut p: Vec<Vec<u8>> = vec![vec![0u8; count]; N];
        shuffle_planes(&src, planes_mut::<N>(&mut p)).unwrap();
        for i in 0..count {
            for k in 0..N {
                assert_eq!(p[k][i], src[i * N + k], "N={N} count={count} i={i} k={k}");
            }
        }
        let mut back = vec![0u8; count * N];
        unshuffle_planes(planes_ref::<N>(&p), &mut back).unwrap();
        assert_eq!(back, src, "N={N} count={count}");
    }
    for count in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 47, 64, 65, 129, 1000] {
        check::<2>(count);
        check::<3>(count);
        check::<4>(count);
        check::<8>(count);
    }
}

#[test]
fn shuffle_rejects_inexact_lengths_without_writing() {
    let src = bytes(40, 1);

    // Planes of unequal length.
    let (mut a, mut b) = ([0u8; 3], [0u8; 100]);
    assert_eq!(
        shuffle_planes(&src[..6], [&mut a, &mut b]),
        Err(Error::LengthMismatch {
            expected: 3,
            got: 100
        })
    );
    assert_eq!((a, b), ([0; 3], [0; 100]));

    // Source too long, too short, or not a whole number of elements.
    let (mut a, mut b) = ([0u8; 3], [0u8; 3]);
    for len in [0usize, 5, 7, 8, 40] {
        assert_eq!(
            shuffle_planes(&src[..len], [&mut a, &mut b]),
            Err(Error::LengthMismatch {
                expected: 6,
                got: len
            })
        );
    }
    assert_eq!((a, b), ([0; 3], [0; 3]));

    let mut sink = [0u8; 4];
    assert_eq!(
        shuffle_planes(&[], [&mut sink, &mut [], &mut [], &mut []]),
        Err(Error::LengthMismatch {
            expected: 4,
            got: 0
        })
    );
    assert_eq!(sink, [0; 4]);
    shuffle_planes::<4>(&[], [&mut [], &mut [], &mut [], &mut []]).unwrap();
}

#[test]
fn unshuffle_rejects_inexact_lengths_without_writing() {
    let p = bytes(16, 2);
    let mut out = [0u8; 7];
    assert_eq!(
        unshuffle_planes([&p[..3], &p[..3]], &mut out),
        Err(Error::LengthMismatch {
            expected: 6,
            got: 7
        })
    );
    assert_eq!(out, [0; 7]);

    let mut out = [0u8; 32];
    assert_eq!(
        unshuffle_planes([&p[..8], &p[..8], &p[..8], &p[..7]], &mut out),
        Err(Error::LengthMismatch {
            expected: 8,
            got: 7
        })
    );
    assert_eq!(
        unshuffle_planes([&p[..4]; 8], &mut out[..31]),
        Err(Error::LengthMismatch {
            expected: 32,
            got: 31
        })
    );
    assert_eq!(out, [0; 32]);
    unshuffle_planes([&p[..4]; 8], &mut out).unwrap();
}

#[test]
fn flat_shuffle_bytes_and_unshuffle_bytes_roundtrip_and_match_scalar() {
    let simd_codec = Codec::new();
    let scalar_codec = Codec::scalar();
    assert_eq!(Codec::default(), simd_codec);

    for elem_size in [1usize, 2, 3, 4, 5, 8, 16] {
        for count in thin(
            &[0usize, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257],
            3,
        ) {
            let len = count * elem_size;
            let src = bytes(len, (elem_size * 1009 + count) as u64);

            let mut shuf_simd = vec![0u8; len];
            let mut shuf_scalar = vec![0u8; len];
            let mut shuf_free = vec![0u8; len];
            simd_codec
                .shuffle_bytes(&src, &mut shuf_simd, elem_size)
                .unwrap();
            scalar_codec
                .shuffle_bytes(&src, &mut shuf_scalar, elem_size)
                .unwrap();
            shuffle_bytes(&src, &mut shuf_free, elem_size).unwrap();
            assert_eq!(shuf_simd, shuf_scalar, "shuffle elem={elem_size} n={count}");
            assert_eq!(shuf_simd, shuf_free);

            for i in 0..count {
                for k in 0..elem_size {
                    assert_eq!(
                        shuf_simd[k * count + i],
                        src[i * elem_size + k],
                        "layout elem={elem_size} n={count} i={i} k={k}"
                    );
                }
            }

            let mut back_simd = vec![0u8; len];
            let mut back_scalar = vec![0u8; len];
            let mut back_free = vec![0u8; len];
            simd_codec
                .unshuffle_bytes(&shuf_simd, &mut back_simd, elem_size)
                .unwrap();
            scalar_codec
                .unshuffle_bytes(&shuf_simd, &mut back_scalar, elem_size)
                .unwrap();
            unshuffle_bytes(&shuf_simd, &mut back_free, elem_size).unwrap();
            assert_eq!(back_simd, src, "unshuffle elem={elem_size} n={count}");
            assert_eq!(back_scalar, src);
            assert_eq!(back_free, src);
        }
    }
}

#[test]
fn flat_shuffle_rejects_invalid_elem_size_and_lengths_without_writing() {
    let src = bytes(12, 7);
    let mut dst = [0xAAu8; 12];

    assert_eq!(
        shuffle_bytes(&src, &mut dst, 0),
        Err(Error::ZeroElementSize)
    );
    assert_eq!(
        unshuffle_bytes(&src, &mut dst, 0),
        Err(Error::ZeroElementSize)
    );
    assert_eq!(
        shuffle_bytes(&src, &mut dst[..10], 4),
        Err(Error::LengthMismatch {
            expected: 12,
            got: 10
        })
    );
    assert_eq!(
        unshuffle_bytes(&src, &mut dst[..10], 4),
        Err(Error::LengthMismatch {
            expected: 12,
            got: 10
        })
    );
    assert_eq!(
        shuffle_bytes(&src[..7], &mut dst[..7], 4),
        Err(Error::LengthMismatch {
            expected: 8,
            got: 7
        })
    );
    assert_eq!(
        unshuffle_bytes(&src[..7], &mut dst[..7], 4),
        Err(Error::LengthMismatch {
            expected: 8,
            got: 7
        })
    );
    assert!(dst.iter().all(|&b| b == 0xAA));
}

#[test]
fn unshuffle_simd_misaligned_subslices_match_scalar_and_preserve_guards() {
    const PAD: u8 = 0x9E;
    let simd_codec = Codec::new();
    let scalar_codec = Codec::scalar();

    for elem_size in [2usize, 4, 8, 16] {
        for count in thin(&[1usize, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129], 3) {
            let len = count * elem_size;
            let src = bytes(len, (elem_size * 53 + count) as u64);
            let mut expected = vec![0u8; len];
            scalar_codec
                .unshuffle_bytes(&src, &mut expected, elem_size)
                .unwrap();

            for off in thin(&offsets(), 2) {
                let mut src_buf = vec![PAD; off + len + 9];
                src_buf[off..off + len].copy_from_slice(&src);
                let mut dst_buf = vec![PAD; off + len + 9];
                simd_codec
                    .unshuffle_bytes(
                        &src_buf[off..off + len],
                        &mut dst_buf[off..off + len],
                        elem_size,
                    )
                    .unwrap();
                assert_eq!(
                    &dst_buf[off..off + len],
                    &expected[..],
                    "elem={elem_size} count={count} off={off}"
                );
                assert!(dst_buf[..off].iter().all(|&b| b == PAD));
                assert!(dst_buf[off + len..].iter().all(|&b| b == PAD));
            }
        }
    }
}

#[test]
fn split_unshuffle_matches_scalar_in_both_predictor_byte_orders() {
    use crate::ByteOrder;

    fn check<const N: usize>(count: usize) {
        let src: [Vec<u8>; N] = core::array::from_fn(|k| bytes(count + k + 1, (k + 1) as u64));
        for order in [ByteOrder::Big, ByteOrder::Little] {
            // Predictor 3 stores the most significant plane first.
            let planes: [&[u8]; N] = core::array::from_fn(|k| {
                let p = match order {
                    ByteOrder::Big => k,
                    ByteOrder::Little => N - 1 - k,
                };
                &src[p][p + 1..]
            });
            let end = 3 + count * N;
            let mut expected = vec![0xa5; end + 17];
            let mut actual = expected.clone();
            Codec::scalar()
                .unshuffle_planes(planes, &mut expected[3..end])
                .unwrap();
            Codec::new()
                .unshuffle_planes(planes, &mut actual[3..end])
                .unwrap();
            assert_eq!(actual, expected, "width={N} count={count} order={order:?}");
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                not(deltiff_force_scalar)
            ))]
            {
                actual[3..end].fill(0);
                crate::shuffle::simd_neon::unshuffle(planes, &mut actual[3..end]);
                assert_eq!(
                    actual, expected,
                    "NEON width={N} count={count} order={order:?}"
                );
            }
        }
    }

    for count in [0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257] {
        check::<2>(count);
        check::<4>(count);
        check::<8>(count);
    }
}
