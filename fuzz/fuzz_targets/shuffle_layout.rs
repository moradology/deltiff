//! Compare both layouts with a scalar transpose in each direction.
#![no_main]

use arbitrary::Arbitrary;
use deltiff::Error;
use deltiff::shuffle::{shuffle_bytes, shuffle_planes, unshuffle_bytes, unshuffle_planes};
use libfuzzer_sys::fuzz_target;

#[derive(Debug, Arbitrary)]
struct Input {
    size: u8,
    count: u8,
    offset: u8,
    bytes: Vec<u8>,
}

fn check<const N: usize>(input: Input) {
    let n = usize::from(input.count);
    let off = usize::from(input.offset % 32);
    let len = n * N;
    let mut backing = vec![0xa5; off];
    backing.extend(input.bytes.into_iter().cycle().take(len));
    backing.resize(off + len, 0x5a);
    let src = &backing[off..];

    let mut shuffled = vec![0; len];
    let mut unshuffled = vec![0; len];
    for i in 0..n {
        for k in 0..N {
            shuffled[k * n + i] = src[i * N + k];
            unshuffled[i * N + k] = src[k * n + i];
        }
    }

    let mut out = vec![0xa5; off + len + 1];
    let dst = &mut out[off..off + len];
    let mut planes: [Vec<u8>; N] = std::array::from_fn(|_| vec![0x55; n]);
    shuffle_planes(src, planes.each_mut().map(Vec::as_mut_slice)).unwrap();
    shuffle_bytes(src, dst, N).unwrap();
    assert_eq!(dst, shuffled);
    assert_eq!(planes.concat(), dst);

    let mut back = vec![0x55; len];
    unshuffle_bytes(dst, &mut back, N).unwrap();
    assert_eq!(back, src);
    back.fill(0xaa);
    unshuffle_planes(planes.each_ref().map(Vec::as_slice), &mut back).unwrap();
    assert_eq!(back, src);

    // Interpret the same arbitrary bytes as concatenated planes.
    let split: [&[u8]; N] = std::array::from_fn(|k| &src[k * n..(k + 1) * n]);
    unshuffle_planes(split, &mut back).unwrap();
    unshuffle_bytes(src, dst, N).unwrap();
    assert_eq!(dst, unshuffled);
    assert_eq!(back, dst);
    shuffle_bytes(dst, &mut back, N).unwrap();
    assert_eq!(back, src);
    shuffle_planes(dst, planes.each_mut().map(Vec::as_mut_slice)).unwrap();
    assert_eq!(planes.concat(), src);
    assert!(out[..off].iter().all(|&v| v == 0xa5));
    assert_eq!(out[off + len], 0xa5);

    // Invalid lengths must fail before any output is written.
    out.fill(0xa5);
    for op in [shuffle_bytes, unshuffle_bytes] {
        assert_eq!(op(src, &mut out[off..], 0), Err(Error::ZeroElementSize));
        assert!(matches!(
            op(src, &mut out[off..], N),
            Err(Error::LengthMismatch { .. })
        ));
        if N > 1 && n > 0 {
            assert!(matches!(
                op(&src[..len - 1], &mut out[off..off + len - 1], N),
                Err(Error::LengthMismatch { .. })
            ));
        }
    }
    planes[N - 1].push(0);
    let before = planes.clone();
    assert!(matches!(
        shuffle_planes(src, planes.each_mut().map(Vec::as_mut_slice)),
        Err(Error::LengthMismatch { .. })
    ));
    assert_eq!(planes, before);
    assert!(matches!(
        unshuffle_planes(
            planes.each_ref().map(Vec::as_slice),
            &mut out[off..off + len]
        ),
        Err(Error::LengthMismatch { .. })
    ));
    assert!(out.iter().all(|&v| v == 0xa5));
}

fuzz_target!(|input: Input| match input.size % 6 {
    0 => check::<1>(input),
    1 => check::<2>(input),
    2 => check::<4>(input),
    3 => check::<8>(input),
    4 => check::<3>(input),
    _ => check::<16>(input),
});
