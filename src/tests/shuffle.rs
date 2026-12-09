use super::bytes;
use crate::shuffle::*;

#[test]
fn unshuffle_planes_2_4_8_exact() {
    for count in [0usize, 1, 15, 16, 17, 33, 64] {
        let p: Vec<Vec<u8>> = (0..8)
            .map(|k| {
                (0..count)
                    .map(|i| (i.wrapping_mul(2 * k + 3) + k + 1) as u8)
                    .collect()
            })
            .collect();

        let mut out2 = vec![0u8; count * 2];
        unshuffle_planes_2(&p[0], &p[1], &mut out2);
        for i in 0..count {
            assert_eq!(&out2[i * 2..i * 2 + 2], &[p[0][i], p[1][i]]);
        }

        let mut out4 = vec![0u8; count * 4];
        unshuffle_planes_4(&p[0], &p[1], &p[2], &p[3], &mut out4);
        for i in 0..count {
            assert_eq!(
                &out4[i * 4..i * 4 + 4],
                &[p[0][i], p[1][i], p[2][i], p[3][i]]
            );
        }

        let mut out8 = vec![0u8; count * 8];
        let planes: [&[u8]; 8] = std::array::from_fn(|k| p[k].as_slice());
        unshuffle_planes_8(planes, &mut out8);
        for i in 0..count {
            let expect: Vec<u8> = (0..8).map(|k| p[k][i]).collect();
            assert_eq!(&out8[i * 8..i * 8 + 8], expect.as_slice());
        }
    }
}

#[test]
fn shuffle_then_unshuffle_roundtrips_across_counts() {
    for count in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 47, 64, 65, 129, 1000] {
        let src2 = bytes(count * 2, 2);
        let (mut a, mut b) = (vec![0u8; count], vec![0u8; count]);
        shuffle_planes_2(&src2, &mut a, &mut b);
        for i in 0..count {
            assert_eq!([a[i], b[i]], [src2[i * 2], src2[i * 2 + 1]]);
        }
        let mut back = vec![0u8; count * 2];
        unshuffle_planes_2(&a, &b, &mut back);
        assert_eq!(back, src2, "elem 2 count={count}");

        let src4 = bytes(count * 4, 4);
        let mut p: Vec<Vec<u8>> = vec![vec![0u8; count]; 4];
        let [p0, p1, p2, p3] = &mut p[..] else {
            unreachable!()
        };
        shuffle_planes_4(&src4, p0, p1, p2, p3);
        for i in 0..count {
            for k in 0..4 {
                assert_eq!(p[k][i], src4[i * 4 + k], "elem 4 count={count} i={i} k={k}");
            }
        }
        let mut back = vec![0u8; count * 4];
        unshuffle_planes_4(&p[0], &p[1], &p[2], &p[3], &mut back);
        assert_eq!(back, src4, "elem 4 count={count}");

        let src8 = bytes(count * 8, 8);
        let mut p8: Vec<Vec<u8>> = vec![vec![0u8; count]; 8];
        let planes: [&mut [u8]; 8] = {
            let mut it = p8.iter_mut().map(|v| v.as_mut_slice());
            std::array::from_fn(|_| it.next().unwrap())
        };
        shuffle_planes_8(&src8, planes);
        let planes: [&[u8]; 8] = std::array::from_fn(|k| p8[k].as_slice());
        let mut back = vec![0u8; count * 8];
        unshuffle_planes_8(planes, &mut back);
        assert_eq!(back, src8, "elem 8 count={count}");
    }
}

#[test]
fn shuffle_and_unshuffle_clamp_to_shortest_slice_without_panicking() {
    let src = bytes(40, 1);
    let mut a = [0u8; 3];
    let mut b = [0u8; 100];
    shuffle_planes_2(&src, &mut a, &mut b);
    assert_eq!(a, [src[0], src[2], src[4]]);
    assert_eq!(b[3], 0);

    let mut out = [0u8; 7]; // room for 3 two-byte elements
    unshuffle_planes_2(&src, &src, &mut out);
    assert_eq!(&out[..6], &[src[0], src[0], src[1], src[1], src[2], src[2]]);
    assert_eq!(out[6], 0);

    let mut sink = [0u8; 4];
    shuffle_planes_4(&[], &mut sink, &mut [], &mut [], &mut []);
    assert_eq!(sink, [0; 4]);
}
