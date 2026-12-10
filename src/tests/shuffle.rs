use super::bytes;
use crate::Error;
use crate::shuffle::{shuffle_planes, unshuffle_planes};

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
